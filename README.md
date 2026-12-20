# grawpy
Graph rag experiments

### Next steps
- Add a graphing strategy on each benchmark e.g., ultradomain
- Use graph spectracl clustering to find the graph subset? But the key is how similarity is defined and between which components it is defined. Use minimal hyperparameters in graph construction.
- Entities, concepts
- Chunks and chunk affinity matrix (inverse similarities to run shortest path during inference.)
- Directed graphs between successive chunks with concept and entity anchors.

## Inference
- Query augmentation. Extract entities and concepts which relate them in a query.
- Do graph retrieval using shortest path.
- Where shortest path comes in: starting from a root concept the shortest path identifies those related documents which are necessary to relate the root concept to the terminal concept. Identify the root and the terminal concepts, their entities, and the relationships between those entities in the query?

Why use document chunks in a graph?
- Because concepts which appear in one part of the document containing entities and relationships between them can appear in other parts of the document under identical concepts or related concepts with additional entities and their relationships.