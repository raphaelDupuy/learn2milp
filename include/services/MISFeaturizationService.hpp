#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

#include "problems/MIS.hpp"
#include "problems/Problem.hpp"

/*
 * Turns the strong branching samples collected on one instance into a
 * training table: one row per branching candidate, with the features of
 * learning/MISBranchingFeatures.h and the expert's answer.
 *
 * The features are computed by the function that the learned branching
 * rule calls inside SCIP, from the same inputs: training and inference
 * cannot disagree on what a feature means.
 *
 * Columns of the table:
 *
 *   sample_index, candidate_position, vertex_id   identify the candidate
 *                                                 (as in the sample tables)
 *   node_cutoff, expert_selection_valid           copied from the node
 *   evaluated                                     1 if strong branching
 *                                                 evaluated the candidate
 *   score, expert_rank, expert_selected           the expert's answer
 *   then one column per feature, named after the feature
 *
 * Every sample is kept. For imitation learning, use the samples with
 * node_cutoff = 0, expert_selection_valid = 1 and all candidates
 * evaluated: in the others the expert's choice is arbitrary or missing.
 */

struct MISFeaturizationResult
{
    std::size_t numberOfSamples = 0;
    std::size_t numberOfCandidates = 0;

    // Samples in which the expert's choice is meaningful (see above).
    std::size_t numberOfUsableSamples = 0;
};

// The rule above: true if the expert's choice in a sample is meaningful.
bool isUsableMISSample(
    long long nodeCutoff,
    long long expertSelectionValid,
    bool allCandidatesEvaluated
);

/*
 * Counts the usable samples of the node and candidate tables written by
 * the data collection, without computing any feature. countable is false
 * (and usable 0) if the tables lack a column the rule needs, as those of
 * an older format. Fails, with an explanation in errorMessage, if a table
 * cannot be read or is malformed.
 */
bool countUsableMISStrongBranchingSamples(
    const std::filesystem::path& nodesPath,
    const std::filesystem::path& candidatesPath,
    long long& usable,
    bool& countable,
    std::string& errorMessage
);

// Header row of the feature table, without the trailing line break. The
// covering features (learning/MISBranchingFeatures.h) are only written
// for the problems that have covering rows, and the packing features for
// those that have packing rows.
std::string misFeatureTableHeader(
    bool coveringFeatures = false,
    bool packingFeatures = false
);

/*
 * Reads the node and candidate tables written by the data collection for
 * the given instance, and writes the feature table.
 *
 * The output file is never overwritten. On failure, no output file is
 * left behind and errorMessage describes the problem.
 */
bool featurizeStrongBranchingSamples(
    const ProblemInstance& instance,
    const std::filesystem::path& nodesPath,
    const std::filesystem::path& candidatesPath,
    const std::filesystem::path& outputPath,
    MISFeaturizationResult& result,
    std::string& errorMessage
);

// The samples of a maximum independent set.
bool featurizeMISStrongBranchingSamples(
    const MISInstance& instance,
    const std::filesystem::path& nodesPath,
    const std::filesystem::path& candidatesPath,
    const std::filesystem::path& outputPath,
    MISFeaturizationResult& result,
    std::string& errorMessage
);
