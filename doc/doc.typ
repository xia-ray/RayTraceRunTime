#import "@preview/cetz:0.5.3": tree, canvas, draw
#import "TypstTemplate/lib.typ": casual, emph, formal, secondary

#show: casual

#set document(
  title: "RayTraceRuntime",
  author: "",
  date: datetime.today(),
)

#title()

= Background

BVH traversal with memory constraints.

= BVH Construction & Traversal

The project uses the SAH BVH construction algorithm.
Importantly, this is a *top-down* construction algorithm.
Therefore, the runtime BVH allocator can operate on this assumption.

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

Node Definition:
```cpp
using BVHNodeIdx = int32_t;

struct BVHNode {
  vec3f lb;
  union {
    BVHNodeIdx children_st;
    int32_t tri_st;
  } child_st;
  vec3f ub;
  int32_t tri_cnt;
};
```

== Construction

/ DFS:
```
BVHNode Build(triangles):
  root = BVHNode{};
  if Count(triangles) < 3:
    root.triangles = triangles
  else:
    root.children = allocator.AllocChildren()
    children_tri = SAH(triangles)
    for child, child_tri in zip(root.children,
                                children_tri):
      child = Build(child_tri)
  return root
```

/ BFS:
```
queue = (BVHNodeRef, Triangles)[]
while !Empty(queue):
  node, triangles = queue.pop()
  if Count(triangles) < 3:
    node.triangles = triangles
  else
    children_tri = SAH(triangles)
    children = allocator.AllocChildren()
    node.children = children
    for child, child_tri in zip(children,
                                children_tri):
      queue.push(child, child_tri)
```

In order to allow for more complex allocation strategies, we expose more information to the allocator:
```cpp
BVHChildrenRef AllocChildren(BVHNodeIdx parent);
```

Overall, the BVH pool api looks like:
```cpp
class BVHPage {
  BVHNodeIdx node_cnt, front_idx;
  BVHNode* data;
};

class BVHPool {
 public:
  pair<span<BVHNode, 4>, BVHNodeIdx> AllocChildren(BVHNodeRef parent);
  BVHPage ActivePage() const;
  void LoadPage(PageIdx page_idx);
};
```

== Traverse

In order to allow for more diverse traverse strategies,
we organize rays into batches for more flexible scheduling.
The traversal state is tracked with:
```cpp
struct State {
  sycl::Buffer<Candidate, 1> candidates;
  sycl::Buffer<RayIntersection> intersections;
};
```

With limited BVH memory, it is impossible to guarantee complete traversal in a single pass.
If some BVH nodes are not in active vram, page swapping is needed.
Therefore, the traversal is organized into several passes:
