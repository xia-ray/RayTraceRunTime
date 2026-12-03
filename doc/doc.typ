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
one resident page at a time, then returns enough state for the host to resume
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

The same tree can be laid out in depth first or breadth first order. With the
current append-only pool, depth first construction tends to place nodes from
the same subtree near each other. `DFSForward` puts the root first;
`DFSBackward` puts it last, so the first pass starts on a different part of
the layout. Breadth first construction groups nodes from the same level,
which can help rays share upper-level work but can split a path down the
tree across more pages. All layouts use the same depth first tracing kernel,
so the useful notion of locality is how much of each ray's path can be
traced before another page is needed.

The pseudocode below omits bounds and depth bookkeeping. Each job represents
a contiguous triangle range; `split` partitions it in place.

*DFSForward* writes into a slot that has already been allocated.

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

*DFSBackward* returns a node value. It still reserves sibling slots together
before recursing; only the root slot is allocated after construction.

```
value = build(scene)
root = allocate_node()
nodes[root] = value

build(job):
    if size(job) <= 2:
        return leaf(job)
    a, b = split(job)
    left, right = allocate_children(parent=unknown)
    nodes[left] = build(a)
    nodes[right] = build(b)
    return branch(job, left)
```

*BFS* replaces recursive calls with a first-in, first-out queue. Each queued
job records its already allocated slot.

```
root = allocate_node()
queue.push((root, scene))
while queue is not empty:
    slot, job = queue.pop_front()
    if size(job) <= 2:
        nodes[slot] = leaf(job)
        continue
    left, right = allocate_children(parent=slot)
    nodes[slot] = branch(job, left)
    a, b = split(job)
    queue.push((left, a))
    queue.push((right, b))
```

=== Host layout and paging

The runtime copies one full page at a time into a reusable device allocation.
The budget applies only to resident BVH nodes; geometry, rays, hits, and
scratch space are separate. Using one resident page gives an unambiguous
bound on BVH node memory and makes transfer costs easy to observe. It also
means a pass pays for the full copy even if rays visit only a few nodes on
that page.

*The paging contract is subject to change.* Pages currently correspond to
contiguous ranges of host node indices, with a uniform capacity derived from
the memory budget and a potentially shorter final page. The pool can
influence membership through node placement, but it does not define page
boundaries. This makes a page cheap to identify and copy. Pool-defined pages
or pages that gather noncontiguous nodes are possible directions; either
would require the scheduler, transfer code, and kernel to share a different
mapping from node to page.

== Traverse

A candidate is a ray paired with a node where traversal can begin or resume.
The scheduler chooses a page containing pending work, the runtime loads it,
and the device advances each candidate as far as the current page allows.
The current greedy scheduler favors the page requested by the most distinct
rays. This spreads the cost of a transfer across rays without counting a ray
multiple times simply because it has multiple pending branches on that page.
It is a heuristic: a request count does not predict how many nodes the
kernel will visit or what the next pass will cost.

Each work item starts with its own depth first stack and stops as soon as
the top pending node is off-page. Leaving that stack intact keeps its size
bounded by the tree depth. The cost is that a resident node deeper in the
stack may be deferred as well. The CPU merges closest hits and flattens
unfinished stacks into candidates for the next pass. This avoids concurrent
updates to a shared candidate queue or a shared hit record in the kernel,
at the cost of a host synchronization and compaction step after each pass.

The host and device meet at each pass boundary:

```
pending = one (ray, root) candidate per ray
while pending is not empty:
    page = scheduler.choose(pending)
    copy_entire_page_to_device(page)
    in parallel for each c in pending:
        results[c] = trace_until_off_page(c, page, closest)
    merge_hits_on_cpu(closest, results)
    pending = flatten_unfinished_stacks_on_cpu(results)
```

The baseline launches work over the entire candidate pool, including
candidates that immediately stop because their starting node is off-page.
Keeping candidates grouped by page could reduce that work, but would require
maintaining those groups as traversal produces new candidates. The current
loop keeps a single pool and ends when no candidates remain.

=== Evaluating the design

The example provides a repeatable camera workload and uses `DFSForward`,
the linear node pool, and the greedy scheduler. Hierarchical trace scopes
separate construction, page selection, copying, device traversal, and CPU
compaction so a layout or scheduler comparison can show where time changed.

Pass count and total candidates show how often unfinished work is revisited.
The fraction of candidates starting on the selected page shows how much of
a launch can begin traversal. Neither quantity measures nodes visited: one
candidate may traverse a large subtree, and one ray may leave multiple
candidates after a pass.


= Reference Designs

TODO: Implement these:
- Treelet Accelerated Ray Tracing on GPUs（ASPLOS 2025）
- Architecture Considerations for Tracing Incoherent Rays（HPG 2010）
- Faster Ray Tracing through Hierarchy Cut Code（CGF 2024）
- Out-of-Core GPU Path Tracing on Large Instanced Scenes via Geometry Streaming（2022）
- Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs（HPG 2017）