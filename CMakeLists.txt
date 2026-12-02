cmake_minimum_required(VERSION 3.20)

project(learn2milp
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Branching features and model evaluation: plain C without SCIP, shared
# by the offline featurizer and by the learned branching rule.
add_library(mis_learning STATIC
    src/learning/MISBranchingFeatures.c
    src/learning/MISBranchingModel.c
)

target_include_directories(mis_learning
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

# Argument parsing shared by the mis-* command line tools.
add_library(command_line STATIC
    src/tools/CommandLine.cpp
)

target_include_directories(command_line
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

add_library(mis_branching STATIC
    src/branching/MISFullstrongBranchrule.c
    src/branching/MISLearnedBranchrule.c
    src/branching/MISVertexMapping.c
)

target_include_directories(mis_branching
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(mis_branching
    PUBLIC
    mis_learning
    scip
)

# SCIP cut selection plugins.
add_library(mis_cutting STATIC
    src/cuts/MISLookaheadCutsel.c
    src/cuts/MISNodeLog.c
    src/cuts/MISSeparationGate.c
)

target_include_directories(mis_cutting
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(mis_cutting
    PUBLIC
    scip
)

add_executable(learn2milp
    src/main.cpp
    src/problems/MIS.cpp
    src/problems/Problem.cpp
    src/problems/SetCover.cpp
    src/problems/CombinatorialAuction.cpp
    src/problems/DominatingSet.cpp
    src/generators/BarabasiAlbertGenerator.cpp
    src/generators/ErdosRenyiGenerator.cpp
    src/generators/MISGenerator.cpp
    src/io/MISInstanceIO.cpp
    src/io/SetCoverInstanceIO.cpp
    src/io/CombinatorialAuctionInstanceIO.cpp
    src/services/MISGenerationService.cpp
    src/services/MISInstanceLoadingService.cpp
    src/services/MISSolvingService.cpp
    src/services/MISBenchmarkService.cpp
    src/services/MISSolverSettings.cpp
    src/services/SCIPStatusName.cpp
    src/services/MISFeatureExtractor.cpp
    src/io/MISBranchingModelIO.cpp
    src/learning/MISAdjacency.cpp
    src/services/MISDatasetInspectionService.cpp
    src/services/MISFeaturizationService.cpp
    src/io/CsvReader.cpp
    src/io/MISStrongBranchingSampleIO.cpp
    src/ui/FileBrowser.cpp
    src/ui/TerminalInput.cpp
    src/ui/TerminalUI.cpp
    src/io/InstanceMetadataIO.cpp
    src/learning/ProblemAdjacency.cpp
)

target_include_directories(learn2milp
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(learn2milp
    PRIVATE
    command_line
    mis_branching
    mis_cutting
)

add_executable(mis-generator
    src/tools/mis_generator_main.cpp
    src/services/MISGenerationService.cpp
    src/generators/BarabasiAlbertGenerator.cpp
    src/generators/ErdosRenyiGenerator.cpp
    src/generators/MISGenerator.cpp
    src/io/MISInstanceIO.cpp
    src/io/InstanceMetadataIO.cpp
)

target_include_directories(mis-generator
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(mis-generator
    PRIVATE
    command_line
)

# Job-shop instances (Taillard's generator); no SCIP needed.
add_executable(jssp-generator
    src/tools/jssp_generator_main.cpp
    src/services/JSSPGenerationService.cpp
    src/generators/TaillardGenerator.cpp
    src/problems/JSSP.cpp
    src/io/JSSPInstanceIO.cpp
    src/io/InstanceMetadataIO.cpp
)

target_include_directories(jssp-generator
    PRIVATE
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(jssp-generator
    PRIVATE
    command_line
)

add_executable(mis-collector
    src/tools/mis_collector_main.cpp
    src/problems/MIS.cpp
    src/problems/Problem.cpp
    src/problems/SetCover.cpp
    src/problems/CombinatorialAuction.cpp
    src/problems/DominatingSet.cpp
    src/io/MISInstanceIO.cpp
    src/io/SetCoverInstanceIO.cpp
    src/io/CombinatorialAuctionInstanceIO.cpp
    src/io/InstanceMetadataIO.cpp
    src/io/MISStrongBranchingSampleIO.cpp
    src/io/MISBranchingModelIO.cpp
    src/learning/MISAdjacency.cpp
    src/services/MISInstanceLoadingService.cpp
    src/services/MISCollectionService.cpp
    src/services/MISSolverSettings.cpp
    src/services/SCIPStatusName.cpp
    src/learning/ProblemAdjacency.cpp
)

target_link_libraries(mis-collector
    PRIVATE
    command_line
    mis_branching
)

add_executable(mis-benchmark
    src/tools/mis_benchmark_main.cpp
    src/problems/MIS.cpp
    src/problems/Problem.cpp
    src/problems/SetCover.cpp
    src/problems/CombinatorialAuction.cpp
    src/problems/DominatingSet.cpp
    src/io/MISInstanceIO.cpp
    src/io/SetCoverInstanceIO.cpp
    src/io/CombinatorialAuctionInstanceIO.cpp
    src/io/InstanceMetadataIO.cpp
    src/services/MISInstanceLoadingService.cpp
    src/io/MISBranchingModelIO.cpp
    src/learning/MISAdjacency.cpp
    src/services/MISBenchmarkService.cpp
    src/services/MISSolverSettings.cpp
    src/services/SCIPStatusName.cpp
    src/learning/ProblemAdjacency.cpp
)

target_link_libraries(mis-benchmark
    PRIVATE
    command_line
    mis_branching
    mis_cutting
)

add_executable(mis-featurizer
    src/tools/mis_featurizer_main.cpp
    src/io/CsvReader.cpp
    src/io/MISInstanceIO.cpp
    src/io/SetCoverInstanceIO.cpp
    src/io/CombinatorialAuctionInstanceIO.cpp
    src/io/InstanceMetadataIO.cpp
    src/io/MISStrongBranchingSampleIO.cpp
    src/learning/MISAdjacency.cpp
    src/services/MISInstanceLoadingService.cpp
    src/services/MISFeaturizationService.cpp
    src/learning/ProblemAdjacency.cpp
    src/problems/Problem.cpp
    src/problems/MIS.cpp
    src/problems/SetCover.cpp
    src/problems/CombinatorialAuction.cpp
    src/problems/DominatingSet.cpp
)

target_link_libraries(mis-featurizer
    PRIVATE
    command_line
    mis_learning
    scip
)

include(CTest)

if(BUILD_TESTING)
    add_executable(test_CommandLine
        tests/test_CommandLine.cpp
    )

    target_link_libraries(test_CommandLine
        PRIVATE
        command_line
    )

    add_test(
        NAME CommandLine
        COMMAND test_CommandLine
    )

    add_executable(test_MISFullstrongBranchrule
        tests/test_MISFullstrongBranchrule.cpp
    )

    target_link_libraries(test_MISFullstrongBranchrule
        PRIVATE
        mis_branching
    )

    add_test(
        NAME MISFullstrongBranchrule
        COMMAND test_MISFullstrongBranchrule
    )

    add_executable(test_MISFullstrongOracle
        tests/test_MISFullstrongOracle.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISInstanceIO.cpp
    )

    target_link_libraries(test_MISFullstrongOracle
        PRIVATE
        mis_branching
    )

    add_test(
        NAME MISFullstrongOracle
        COMMAND test_MISFullstrongOracle
    )

    add_executable(test_MISBranchingFeatures
        tests/test_MISBranchingFeatures.cpp
        src/learning/MISAdjacency.cpp
    )

    target_link_libraries(test_MISBranchingFeatures
        PRIVATE
        mis_learning
        scip
    )

    add_test(
        NAME MISBranchingFeatures
        COMMAND test_MISBranchingFeatures
    )

    add_executable(test_MISBranchingModelIO
        tests/test_MISBranchingModelIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
    )

    target_link_libraries(test_MISBranchingModelIO
        PRIVATE
        mis_learning
    )

    add_test(
        NAME MISBranchingModelIO
        COMMAND test_MISBranchingModelIO
    )

    add_executable(test_MISLearnedBranchrule
        tests/test_MISLearnedBranchrule.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISSolverSettings.cpp
        src/io/MISInstanceIO.cpp
    )

    target_link_libraries(test_MISLearnedBranchrule
        PRIVATE
        mis_branching
    )

    add_test(
        NAME MISLearnedBranchrule
        COMMAND test_MISLearnedBranchrule
    )

    add_executable(test_CsvReader
        tests/test_CsvReader.cpp
        src/io/CsvReader.cpp
    )

    target_include_directories(test_CsvReader
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME CsvReader
        COMMAND test_CsvReader
    )

    add_executable(test_MISFeaturizationService
        tests/test_MISFeaturizationService.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/CsvReader.cpp
        src/io/MISInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISFeaturizationService.cpp
        src/services/MISSolverSettings.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_link_libraries(test_MISFeaturizationService
        PRIVATE
        mis_branching
        mis_learning
    )

    add_test(
        NAME MISFeaturizationService
        COMMAND test_MISFeaturizationService
            ${PROJECT_BINARY_DIR}/test_mis_featurization_service
    )

    add_executable(test_MISStrongBranchingSampleIO
        tests/test_MISStrongBranchingSampleIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
    )

    target_include_directories(test_MISStrongBranchingSampleIO
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME MISStrongBranchingSampleIO
        COMMAND test_MISStrongBranchingSampleIO
    )

    add_executable(test_MISCollectionService
        tests/test_MISCollectionService.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISCollectionService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_link_libraries(test_MISCollectionService
        PRIVATE
        mis_branching
    )

    add_test(
        NAME MISCollectionService
        COMMAND test_MISCollectionService
            ${PROJECT_BINARY_DIR}/test_mis_collection_service
    )

    add_executable(test_MISDatasetInspectionService
        tests/test_MISDatasetInspectionService.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/BarabasiAlbertGenerator.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/generators/MISGenerator.cpp
        src/io/CsvReader.cpp
        src/io/InstanceMetadataIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/io/MISInstanceIO.cpp
        src/io/SetCoverInstanceIO.cpp
        src/io/CombinatorialAuctionInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISCollectionService.cpp
        src/services/MISDatasetInspectionService.cpp
        src/services/MISFeaturizationService.cpp
        src/services/MISGenerationService.cpp
        src/services/MISInstanceLoadingService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_link_libraries(test_MISDatasetInspectionService
        PRIVATE
        mis_branching
    )

    add_test(
        NAME MISDatasetInspectionService
        COMMAND test_MISDatasetInspectionService
            ${PROJECT_BINARY_DIR}/test_mis_dataset_inspection_service
    )

    add_executable(test_MISBenchmarkService
        tests/test_MISBenchmarkService.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/BarabasiAlbertGenerator.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISBenchmarkService.cpp
        src/services/MISCollectionService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_link_libraries(test_MISBenchmarkService
        PRIVATE
        mis_branching
        mis_cutting
    )

    add_test(
        NAME MISBenchmarkService
        COMMAND test_MISBenchmarkService
            ${PROJECT_BINARY_DIR}/test_mis_benchmark_service
    )

    add_executable(test_DominatingSet
        tests/test_DominatingSet.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/services/MISBenchmarkService.cpp
        src/services/MISCollectionService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_link_libraries(test_DominatingSet
        PRIVATE
        mis_branching
        mis_cutting
    )

    add_test(
        NAME DominatingSet
        COMMAND test_DominatingSet
            ${PROJECT_BINARY_DIR}/test_dominating_set
    )

    add_executable(test_SetCover
        tests/test_SetCover.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/io/CsvReader.cpp
        src/io/InstanceMetadataIO.cpp
        src/io/MISInstanceIO.cpp
        src/io/SetCoverInstanceIO.cpp
        src/io/CombinatorialAuctionInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/learning/ProblemAdjacency.cpp
        src/services/MISBenchmarkService.cpp
        src/services/MISCollectionService.cpp
        src/services/MISFeaturizationService.cpp
        src/services/MISInstanceLoadingService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
    )

    target_link_libraries(test_SetCover
        PRIVATE
        mis_branching
        mis_cutting
    )

    add_test(
        NAME SetCover
        COMMAND test_SetCover
            ${PROJECT_BINARY_DIR}/test_set_cover
    )

    add_executable(test_CombinatorialAuction
        tests/test_CombinatorialAuction.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/io/CsvReader.cpp
        src/io/InstanceMetadataIO.cpp
        src/io/MISInstanceIO.cpp
        src/io/SetCoverInstanceIO.cpp
        src/io/CombinatorialAuctionInstanceIO.cpp
        src/io/MISStrongBranchingSampleIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/learning/ProblemAdjacency.cpp
        src/services/MISBenchmarkService.cpp
        src/services/MISCollectionService.cpp
        src/services/MISFeaturizationService.cpp
        src/services/MISInstanceLoadingService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
    )

    target_link_libraries(test_CombinatorialAuction
        PRIVATE
        mis_branching
        mis_cutting
    )

    add_test(
        NAME CombinatorialAuction
        COMMAND test_CombinatorialAuction
            ${PROJECT_BINARY_DIR}/test_combinatorial_auction
    )

    add_test(
        NAME MISBenchmarkCLI
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_mis_benchmark.sh
            $<TARGET_FILE:mis-generator>
            $<TARGET_FILE:mis-benchmark>
            ${PROJECT_BINARY_DIR}/test_mis_benchmark
    )

    add_test(
        NAME MISCollectorCLI
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_mis_collector.sh
            $<TARGET_FILE:mis-generator>
            $<TARGET_FILE:mis-collector>
            ${PROJECT_BINARY_DIR}/test_mis_collector
    )

    add_executable(test_MISInstanceIO
        tests/test_MISInstanceIO.cpp
        src/io/MISInstanceIO.cpp
    )

    add_executable(test_InstanceMetadataIO
        tests/test_InstanceMetadataIO.cpp
        src/io/InstanceMetadataIO.cpp
    )

    target_include_directories(test_InstanceMetadataIO
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME InstanceMetadataIO
        COMMAND test_InstanceMetadataIO
    )

    add_executable(test_MISFeatureExtractor
        tests/test_MISFeatureExtractor.cpp
        src/services/MISFeatureExtractor.cpp
    )

    target_include_directories(test_MISFeatureExtractor
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    target_link_libraries(test_MISFeatureExtractor
        PRIVATE
        scip
    )

    add_test(
        NAME MISFeatureExtractor
        COMMAND test_MISFeatureExtractor
    )

    add_executable(test_MISInstanceLoadingService
        tests/test_MISInstanceLoadingService.cpp
        src/services/MISInstanceLoadingService.cpp
        src/io/MISInstanceIO.cpp
        src/io/SetCoverInstanceIO.cpp
        src/io/CombinatorialAuctionInstanceIO.cpp
        src/io/InstanceMetadataIO.cpp
        src/problems/Problem.cpp
        src/problems/MIS.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
    )

    target_include_directories(test_MISInstanceLoadingService
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    target_link_libraries(test_MISInstanceLoadingService
        PRIVATE
        scip
    )

    add_test(
        NAME MISInstanceLoadingService
        COMMAND test_MISInstanceLoadingService
    )

    add_executable(test_MISSolvingService
        tests/test_MISSolvingService.cpp
        src/services/MISSolvingService.cpp
        src/services/MISBenchmarkService.cpp
        src/services/MISSolverSettings.cpp
        src/services/SCIPStatusName.cpp
        src/io/MISInstanceIO.cpp
        src/io/MISBranchingModelIO.cpp
        src/learning/MISAdjacency.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/learning/ProblemAdjacency.cpp
    )

    target_include_directories(test_MISSolvingService
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    target_link_libraries(test_MISSolvingService
        PRIVATE
        mis_branching
        mis_cutting
    )

    add_test(
        NAME MISSolvingService
        COMMAND test_MISSolvingService
    )

    add_executable(test_MISLookaheadCutsel
        tests/test_MISLookaheadCutsel.cpp
        src/problems/MIS.cpp
        src/problems/Problem.cpp
        src/problems/SetCover.cpp
        src/problems/CombinatorialAuction.cpp
        src/problems/DominatingSet.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/io/MISInstanceIO.cpp
    )

    target_link_libraries(test_MISLookaheadCutsel
        PRIVATE
        mis_cutting
    )

    add_test(
        NAME MISLookaheadCutsel
        COMMAND test_MISLookaheadCutsel
    )

    add_executable(test_MISGenerationService
        tests/test_MISGenerationService.cpp
        src/services/MISGenerationService.cpp
        src/generators/BarabasiAlbertGenerator.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/generators/MISGenerator.cpp
        src/io/MISInstanceIO.cpp
        src/io/InstanceMetadataIO.cpp
    )

    target_include_directories(test_MISGenerationService
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_executable(test_MISGenerators
        tests/test_MISGenerators.cpp
        src/generators/BarabasiAlbertGenerator.cpp
        src/generators/ErdosRenyiGenerator.cpp
        src/generators/MISGenerator.cpp
    )

    target_include_directories(test_MISGenerators
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME MISGenerators
        COMMAND test_MISGenerators
    )

    add_test(
        NAME MISGenerationService
        COMMAND test_MISGenerationService
            ${PROJECT_BINARY_DIR}/test_mis_generation_service
    )

    add_test(
        NAME MISGeneratorCLI
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_mis_generator.sh
            $<TARGET_FILE:mis-generator>
            ${PROJECT_BINARY_DIR}/test_mis_generator
    )

    add_test(
        NAME TerminalUI
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_terminal_ui.sh
            $<TARGET_FILE:learn2milp>
            ${PROJECT_BINARY_DIR}/test_terminal_ui
    )

    add_test(
        NAME MISGeneratorBatch
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_mis_generator_batch.sh
            $<TARGET_FILE:mis-generator>
            ${PROJECT_BINARY_DIR}/test_mis_generator_batch
    )

    target_include_directories(test_MISInstanceIO
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_executable(test_JSSPInstanceIO
        tests/test_JSSPInstanceIO.cpp
        src/problems/JSSP.cpp
        src/io/JSSPInstanceIO.cpp
    )

    target_include_directories(test_JSSPInstanceIO
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME JSSPInstanceIO
        COMMAND test_JSSPInstanceIO
    )

    add_executable(test_TaillardGenerator
        tests/test_TaillardGenerator.cpp
        src/generators/TaillardGenerator.cpp
        src/problems/JSSP.cpp
        src/io/JSSPInstanceIO.cpp
    )

    target_include_directories(test_TaillardGenerator
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    add_test(
        NAME TaillardGenerator
        COMMAND test_TaillardGenerator
    )

    add_executable(test_JSSPModel
        tests/test_JSSPModel.cpp
        src/generators/TaillardGenerator.cpp
        src/problems/JSSP.cpp
        src/problems/JSSPModel.cpp
        src/io/JSSPInstanceIO.cpp
    )

    target_include_directories(test_JSSPModel
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
    )

    target_link_libraries(test_JSSPModel
        PRIVATE
        scip
    )

    add_test(
        NAME JSSPModel
        COMMAND test_JSSPModel
    )

    add_test(
        NAME JSSPGenerator
        COMMAND bash
            ${PROJECT_SOURCE_DIR}/tests/test_jssp_generator.sh
            $<TARGET_FILE:jssp-generator>
            ${PROJECT_BINARY_DIR}/test_jssp_generator
    )

    add_test(
        NAME MISInstanceIO
        COMMAND test_MISInstanceIO
    )
endif()
