# TODO

## Organize **candidate pool** into **seperate queues** based on **page request**

This happens in the framework universally independent of the scheduler.

## More powerful **scheduler**: Schedule **page swap** & **job** combinations

```cpp
struct PageBluePrint {
  span<Node> nodes;
};
struct Plan {
  vector<span<Node>> nodes;
};
class Scheduler {
  Schedule();
};
```

## Store `t_near` in **candidate** to allow for async branch-cutting
## Seperate **scheduler**(CPU, page swap, traverse queues), **traverse policy** (GPU)
## More **traverse continuation policies**:
Potential Options:
- Stack: don't flatten device candidate stack to 1d candidate array
- Frontier: flatten candidate stack after device traversal
- Full: keep visiting nodes in resident page even if they are not at stack top

## Revised Traverse Loop:

```
Init:
  candidates = [Candidate(root) for rays]
  queues = [Queue(candidates)]
  active_pages = []

while !Empty(candidates):
  active_pages, active_queues = Schedule(active_pages, queues)
  new_candidates = Traverse(active_pages, active_queues)
  queues.merge(new_candidates)

Traverse(pages, queues): // device
  stack traverse / full traverse

Schedule(pages, queues):
  (? flatten queues)
  select active
```