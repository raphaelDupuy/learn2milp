#pragma once

#include <string>
#include <vector>

#include <scip/scip.h>

#include "problems/MIS.hpp"

/*
 * A combinatorial auction: accept bids of largest total price so that no
 * item is sold twice. Every bid asks for a bundle of items.
 *
 *     max  sum of p_j x_j
 *     s.t. sum of x_j over the bids j that ask for item i <= 1
 *                                                        for every item i
 *          x_j binary
 *
 * A set packing problem: the items are its rows. Two bids that ask for a
 * common item are in conflict, and the problem is a maximum weight
 * independent set of the conflict graph whose cliques are the items.
 */
struct CombinatorialAuctionInstance
{
    // Price of each bid, positive.
    std::vector<double> prices;

    // Bids that ask for each item, numbered from 0.
    std::vector<std::vector<int>> items;
};

// Checks that every price is positive and finite and that every item is
// asked for by at least one bid, all in [0, number of bids). Duplicate
// bids in an item are allowed (counted once). On failure, errorMessage
// describes the first problem found.
bool validateCombinatorialAuctionInstance(
    const CombinatorialAuctionInstance& instance,
    std::string& errorMessage
);

// Items without duplicate bids, each sorted by increasing bid.
std::vector<std::vector<int>> canonicalAuctionItems(
    const CombinatorialAuctionInstance& instance
);

// The conflict graph: one vertex per bid, an edge between two bids that
// ask for a common item, edges sorted. The instance must be valid.
MISInstance auctionConflictGraph(const CombinatorialAuctionInstance& instance);

/*
 * Creates the problem in scip, with one constraint per item, and stores
 * the bid variables x_j in vars (owned by the problem, not captured for
 * the caller). Returns SCIP_INVALIDDATA, without creating anything, if
 * the instance is not valid.
 */
SCIP_RETCODE buildCombinatorialAuctionModel(
    SCIP* scip,
    const CombinatorialAuctionInstance& instance,
    std::vector<SCIP_VAR*>& vars
);
