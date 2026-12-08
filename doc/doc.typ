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

The design separates three decisions. The partition algorithm determines which
triangles belong together, the host node pool determines where the resulting
nodes are placed, and the scheduler decides which page to load next. A shared
traversal loop handles transfers, executes the device kernel, and merges the
results. This separation makes it possible to compare layouts or scheduling
policies while keeping the intersection and continuation logic the same.

= BVH Construction & Traversal

The spatial subdivision below illustrates top-down construction. The runtime
uses a binary BVH.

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
maximum number of resident pages. A slot count of `-1` provides enough slots
to fit the packed tree. The budget applies to resident BVH nodes. Geometry,
rays, hits, and scratch space have separate allocations.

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

`BottomUpTreeletPool` adapts the treelet assignment of Aila and Karras.
It scores candidate cuts from the leaves up using the surface area of the
treelet roots and the cost of the remaining subtrees. It then replays the
selected cuts to form contiguous treelets. The objective can favor a treelet
that leaves room unused. This adaptation budgets node storage and treats
sibling pairs as indivisible. Both treelet packers expose the same boundaries
to the scheduler, and a device pass can cross into a treelet that is already
resident.

== Traverse

A candidate stores a node and a conservative lower bound on the distance
at which it can be hit. Each ray's pending stack records its range in a
flat candidate buffer. Grouping stacks by page is a scheduler decision.
The scheduler returns an
optional replacement for each device page slot and an activation flag for
each stack. The greedy scheduler activates stacks for pages requested by
the most distinct rays and prefers a resident page when request counts tie.
The traversal context holds the BVH separately from the mutable state, so
schedulers take both as inputs. The host builds a sorted lookup table from
the occupied ranges. The device binary-searches it and uses the original
slot bounds to address each node.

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

#figure(
  image("asset/traverse_pass-print.svg", width: 70%),
  caption: [Host and device responsibilities across traversal passes.],
)

```
stacks = one root candidate per ray
while stacks is not empty:
    plan = schedule(resident, stacks)
    apply_page_swaps(resident, plan.swaps)
    if state_logging: log_state(stacks, resident, plan)
    results = trace_active_stacks(plan, resident, closest)
    merge_hits_on_cpu(closest, results)
    stacks = compact(stacks, results, closest)
    if counter_logging: log_pass_counters()
```

=== Evaluating the design

The benchmark runs the same camera rays through each configured case. It
starts every BVH build with a fresh copy of the triangle indices because
construction reorders them in place. The current cases compare linear
packing with greedy scheduling against greedy and bottom-up treelet packing
with treelet scheduling. All three use stack continuation and share the same
paging budget.

Each case can enable Perfetto timing, a counter CSV, binary traversal state,
and console logging independently. Timing scopes cover construction, page
selection, page loading, device traversal, and host compaction. The scopes
carry the timestamps needed to calculate pass latency and each stage's share
of a pass. Per-pass counters describe the work that produced those timings.

- *BVH hit rate* is the fraction of device page lookups that find the node
  resident.
- *Active percent* divides the number of scheduled stacks by the number of
  candidate stacks at the start of the pass.
- *Ray completion* is the cumulative share of rays with no pending work after
  compaction. It includes rays that miss and counts each ray once even when
  split-stack continuation produces several stacks for it.

The same pass can have many lookups from one stack. The notebook
`analysis/perf_counters.ipynb` overlays the CSVs so lookup rate can be read
alongside stack counts and ray completion. Each curve in the figure uses
that case's own pass numbers.

#figure(
  image("asset/perf_counters.png", width: 100%),
  caption: [Per-pass counter plots from the benchmark cases.],
)

=== Reconstructing a pass

The state logger captures the scheduler's plan and the resident page table
after page loads, immediately before GPU traversal. The log index records
the scene path and locates the binary files for the packed BVH, input rays,
pass records, and final intersections. The BVH and rays are stored once per
case. Each pass records the resident ranges, page swaps, activation flags,
candidates, and stacks in fixed-width little-endian fields. The viewer can
seek to a selected pass using the counts in each record's header.

The PyVista viewer overlays BVH bounds and a sample of the selected pass's
active rays on the glTF scene. It keeps the camera in place while the pass
slider changes the highlighted nodes and rays. A displayed ray ends at its
final recorded hit position if it hits the scene. That endpoint shows the
result of the whole traversal.

Run `benchmark scene.gltf benchmark-results` and pass the generated
`.traverse.json` index to the viewer script.

```sh
python analysis/render_traverse.py path/to/run.traverse.json
```

#figure(
  image("asset/visualize.png", width: 100%),
  caption: [The pass viewer shows resident BVH nodes in orange and sampled
    active rays in green.],
)

= Designs

TODO: Implement these:
- Treelet Accelerated Ray Tracing on GPUs（ASPLOS 2025）
- Architecture Considerations for Tracing Incoherent Rays（HPG 2010）
- Faster Ray Tracing through Hierarchy Cut Code（CGF 2024）
- Out-of-Core GPU Path Tracing on Large Instanced Scenes via Geometry Streaming（2022）
- Efficient Incoherent Ray Traversal on GPUs Through Compressed Wide BVHs（HPG 2017）
