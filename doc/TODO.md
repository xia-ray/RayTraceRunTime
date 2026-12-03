# TODO

## Add **packing** phase after BVH construction to **pool**
## More **traverse continuation policies**:
Potential Options:
- Stack: don't flatten device candidate stack to 1d candidate array
- Frontier: flatten candidate stack after device traversal
- Full: keep visiting nodes in resident page even if they are not at stack top
## Organize **candidate pool** into **seperate queues** based on **page request**
## More powerful **scheduler**: Schedule **page swap** & **job** combinations
## Store `t_near` in **candidate** to allow for async branch-cutting
## Seperate **scheduler**(CPU, page swap, traverse queues), **traverse policy** (GPU)