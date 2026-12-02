#pragma once

#include <vector>

#include "learning/MISBranchingFeatures.h"
#include "problems/MIS.hpp"
#include "problems/Problem.hpp"

/*
 * Adjacency lists of a MIS instance in the compressed form expected by
 * the branching features: neighbours sorted by increasing vertex id.
 */
struct MISAdjacency
{
    int numberOfVertices = 0;
    std::vector<int> offsets;
    std::vector<int> neighbours;

    // The same edges as a bit matrix (MISFeatureGraph::adjacency_matrix),
    // empty above MIS_ADJACENCY_MATRIX_MAX_VERTICES vertices.
    std::vector<unsigned char> matrix;

    // Covering or packing rows, in the form of MISFeatureGraph (empty for
    // none).
    int numberOfRows = 0;
    bool rowsArePacking = false;
    std::vector<int> rowOffsets;
    std::vector<int> rowVertices;
    std::vector<int> vertexRowOffsets;
    std::vector<int> vertexRows;
    std::vector<double> objective;

    // View for the C feature functions. It points into this object and
    // must not outlive it.
    MISFeatureGraph view() const;
};

// Largest graph given a bit matrix: 8 MB at most.
constexpr int MIS_ADJACENCY_MATRIX_MAX_VERTICES = 8192;

// The instance must be valid (see validateMISInstance()). No covering
// rows.
MISAdjacency buildMISAdjacency(const MISInstance& instance);

// The graph of the problem, with its covering rows (coveringRows()) or
// packing rows (packingRows()) and objective coefficients. The instance must be valid (see
// validateProblemInstance()).
MISAdjacency buildProblemAdjacency(const ProblemInstance& instance);
