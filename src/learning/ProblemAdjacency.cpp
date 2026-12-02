#include "learning/MISAdjacency.hpp"

MISAdjacency buildProblemAdjacency(const ProblemInstance& instance)
{
    MISAdjacency adjacency = buildMISAdjacency(instance.graph);
    const std::vector<std::vector<int>> packing = packingRows(instance);
    const std::vector<std::vector<int>> rows =
        packing.empty() ? coveringRows(instance) : packing;
    const int n = instance.graph.n;

    if (rows.empty())
        return adjacency;

    adjacency.numberOfRows = static_cast<int>(rows.size());
    adjacency.rowsArePacking = !packing.empty();
    adjacency.rowOffsets.assign(rows.size() + 1, 0);
    adjacency.vertexRowOffsets.assign(n + 1, 0);

    for (std::size_t r = 0; r < rows.size(); ++r)
    {
        adjacency.rowOffsets[r + 1] =
            adjacency.rowOffsets[r] + static_cast<int>(rows[r].size());

        for (const int v : rows[r])
            ++adjacency.vertexRowOffsets[v + 1];
    }

    for (int v = 0; v < n; ++v)
        adjacency.vertexRowOffsets[v + 1] += adjacency.vertexRowOffsets[v];

    adjacency.rowVertices.reserve(adjacency.rowOffsets.back());
    adjacency.vertexRows.resize(adjacency.vertexRowOffsets.back());

    std::vector<int> next(
        adjacency.vertexRowOffsets.begin(),
        adjacency.vertexRowOffsets.end() - 1
    );

    // Rows are visited in increasing order: the rows of every vertex come
    // out sorted.
    for (std::size_t r = 0; r < rows.size(); ++r)
    {
        for (const int v : rows[r])
        {
            adjacency.rowVertices.push_back(v);
            adjacency.vertexRows[next[v]++] = static_cast<int>(r);
        }
    }

    adjacency.objective = objectiveCoefficients(instance);

    return adjacency;
}
