#import "@preview/cetz:0.5.3": tree, canvas, draw
#import "TypstTemplate/lib.typ": casual, formal, secondary

#show: formal

#set document(
  title: "RayTraceRuntime",
  author: "",
  date: datetime.today(),
)

#title()

= Background

RayTraceRuntime is an experimental framework for tracing rays when the entire
bounding volume hierarchy (BVH) may not fit within the device memory budget
assigned to it. The host holds the complete tree. The device traces against
the currently resident pages, then returns enough state for the host to resume
unfinished work after a page swap.

The design separates three decisions: the partition algorithm determines which
triangles belong together, the host node pool determines where the resulting
nodes are placed, and the scheduler decides which page to load next. A shared
traversal loop handles transfers, executes the device kernel, and merges the
results. This separation makes it possible to compare layouts or scheduling
policies while keeping the intersection and continuation logic the same.

= BVH Construction & Traversal

The spatial subdivision below illustrates the top-down construction idea.
It is conceptual; the runtime uses a binary BVH.

#canvas({
  import draw: *
  tree.tree(
    (
      $1$,
      (
        $2.1$,
        ($3.1$, $...$),
        ($3.2$, $...$),
        ($3.3$, $...$),
        ($3.4$, $...$)
      ),
      ($2.2$, $3.5$, $...$),
      ($2.3$, $...$),
      ($2.4$, $...$),
    ),
    direction: "down",
    draw-node: (node) => {
      let depth = node.depth
      let n = node.n
      let size = calc.pow(.5, depth)
      let x = size * calc.rem(n, calc.pow(2, depth))
      let y = size * int(n / calc.pow(2, depth))
      rect(
        (-.5, -.5),
        (.5, .5),
        fill: blue.lighten(50%),
        stroke: none
      )
      if node.content.body != [...] {
        rect(
        (x - .5, y - .5),
        (x + size - .5, y + size - .5),
        fill: blue,
        stroke: none,
        )
      }
      content((0, 0), text(fill: white)[#node.content])
    },
  )
})

== Construction

The builder uses a top-down binary tree with binned surface area heuristic
(SAH) partitioning as the current baseline. It partitions triangle indices in
place, giving each leaf a contiguous triangle range without an extra array of
triangle IDs. The tradeoff is that a hit's triangle index refers to the
reordered scene. Storing siblings consecutively lets a node identify both
children with one index.

The two node kinds share the same storage for the child or triangle offset:

```cpp
using NodeIdx = std::int32_t;

struct Node {
  sycl::float3 lb;
  union {
    std::int32_t tri_st;
    NodeIdx child_st;
  };
  sycl::float3 ub;
  std::int32_t tri_cnt; // -1 for internal nodes
};
```

Construction always uses forward depth-first order. It allocates the root
first, then reserves each pair of child slots before recursing. With the
linear pool this tends to place nodes from the same subtree near each other.
Other layouts can be produced during packing without changing construction.

The pseudocode omits bounds and depth bookkeeping. Each job represents a
contiguous triangle range; `split` partitions it in place.

```
root = allocate_node()
fill(root, scene)

fill(slot, job):
    if size(job) <= 2:
        nodes[slot] = leaf(job)
        return
    left, right = allocate_children(parent=slot)
    nodes[slot] = branch(job, left)
    a, b = split(job)
    fill(left, a)
    fill(right, b)
```

=== Host layout and paging

After construction, the pool packs its mutable build storage into the
read-only representation used by traversal. This gives a layout policy a
chance to reorder the completed tree. If it renumbers nodes, it must remap
the child indices, keep sibling pairs consecutive, and report the new root
index. The linear pool passes its array through in allocation order.

`DFSPool` and `BFSPool` record parent indices during construction and use
them to reconnect child pairs during packing. Both place the root first
and move sibling pairs as a unit. DFS packs descendants on the left before
descendants on the right; BFS packs one level at a time. The parent indices
are only needed on the host during packing. Both layouts use the same
`ContinuousPackedPool` format for traversal.

The runtime configures the capacity of each device slot in bytes and a
maximum number of resident pages. A limit of `-1` provides enough slots
to fit the packed tree. These settings bound resident BVH node memory;
geometry, rays, hits, and scratch space are separate.

*The paging contract is subject to change.* The scheduler can load any
nonempty contiguous range from the packed node array that fits in a slot.
Node indices stay stable when the ranges change. The default greedy
scheduler still uses fixed chunks, but a treelet packer can place related
nodes together and expose their ranges to a cooperating scheduler. That
scheduler can choose which ranges to load or combine adjacent treelets
when they fit in one slot.

`TreeletPool` grows each range from a root or sibling pair, taking child
pairs from the cut in order of surface area relative to subtree size.
Pairs that do not fit start later treelets. `TreeletScheduler` uses the
packed boundaries to count distinct rays requesting each treelet and load
the busiest ranges, keeping resident ranges on ties. Use a treelet node
limit no larger than the number of nodes a device slot can hold.

```cpp
constexpr traverse::Config config{
  .page_size = 256 * sizeof(Node), .max_page_count = 4
};
BVH tree(scene, BinnedSAH<12>, TreeletPool<>{256});
traverse::TreeletScheduler scheduler;
auto hits = traverse::Traverse<config, traverse::Continuation::Stack>(
    rays, scene, tree, queue, scheduler);
```

This software baseline adapts the treelet idea to consecutive sibling pairs
and host-scheduled passes. It uses a greedy cut rather than the paper's
bottom-up cost optimization, and traversal can cross between treelets
when both are already resident.

== Traverse

A candidate stores a node and a conservative lower bound on the distance
at which it can be hit. Each ray's pending stack records its range in a
flat candidate buffer. Grouping stacks by page is a scheduler decision.
The scheduler returns an
optional replacement for each device page slot and an activation flag for
each stack. The greedy scheduler activates stacks for pages requested by
the most distinct rays and prefers a resident page when request counts tie.

The FIFO device policy stops at the first missing page. Host compaction
determines how to preserve the unfinished work:

- *Stack* stops at the first missing page and preserves the remaining stack.
- *SplitStack* preserves unvisited input and newly generated candidates as
  separate stacks. Each nonempty stack can be scheduled independently.
- *Frontier* stops at the same point but makes each pending entry its own
  stack. This is the default.

The CPU merges closest hits before compacting continuations. A known hit can
discard a candidate whose distance bound is strictly farther away. Each
kernel still uses a private hit and stack for each work item, avoiding
concurrent updates to shared hit records.

The host and device meet at each pass boundary:

```
stacks = one root candidate per ray
while stacks is not empty:
    swaps, active = scheduler.choose(resident, stacks)
    apply_page_swaps(resident, swaps)
    in parallel for each active stack:
        results[stack] = policy.trace(stack, resident, closest)
    merge_hits_on_cpu(closest, results)
    stacks = compact(stacks, results, closest)
```

=== Evaluating the design

The example provides a repeatable camera workload and uses the linear node
pool and the greedy scheduler. Hierarchical trace scopes
separate construction, page selection, copying, device traversal, and CPU
compaction so a layout or scheduler comparison can show where time changed.

Pass logs separate pages loaded from pages kept resident and report how
many queues and candidates ran. Candidate count does not measure nodes
visited: one candidate may traverse a large subtree, and one ray may leave
multiple candidates after a pass.


= Reference Designs

TODO: Implement these:
- Treelet Accelerated Ray Tracing on GPUs（ASPLOS 2025）
- Architecture Considerations for Tracing Incoherent Rays（HPG 2010）
- Faster Ray Tracing through Hierarchy Cut Code（CGF 2024）
- Out-of-Core GPU Path Tracing on Large Instanced Scenes via Geometry Streaming（2022）
- Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs（HPG 2017）
