#!/bin/bash

# optional: --jet {jet_so} (anywhere in the argument list)
jet_so="NONE"
_args=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --jet) jet_so="$2"; shift 2 ;;
        *) _args+=("$1"); shift ;;
    esac
done
set -- "${_args[@]}"

lammps_root=$1
cxx_standard=$2 # 14, 17
d3_support=$3 # 1, 0
flashTP_so="${4:-NONE}"
oeq_so="${5:-NONE}"
SCRIPT_DIR=$(dirname "${BASH_SOURCE[0]}")
enable_flashTP=0
enable_oeq=0
enable_jet=0

###########################################
# Check if the given arguments are valid  #
###########################################

# Check the number of arguments
if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    echo "Usage: sh patch_lammps.sh {lammps_root} {cxx_standard} {d3_support} {flashTP_so} {oeq_so} [--jet {jet_so}]"
    echo "  {lammps_root}: Root directory of LAMMPS source"
    echo "  {cxx_standard}: C++ standard (14, 17)"
    echo "  {d3_support}: Support for pair_d3 (1, 0)"
    exit 1
fi

# Check if the lammps_root directory exists
if [ ! -d "$lammps_root" ]; then
    echo "Error: No such directory: $lammps_root"
    exit 1
fi

# Check if the given directory is the root of LAMMPS source
if [ ! -d "$lammps_root/cmake" ] && [ ! -d "$lammps_root/potentials" ]; then
    echo "Error: Given $lammps_root is not a root of LAMMPS source"
    exit 1
fi

# Check if the script is being run from the root of SevenNet
if [ ! -f "${SCRIPT_DIR}/pair_e3gnn.cpp" ]; then
    echo "Error: Script executed in a wrong directory"
    exit 1
fi

if [ -f "$flashTP_so" ]; then
    echo "Using flashTP_so: $flashTP_so"
    enable_flashTP=1
elif [ "$flashTP_so" = "NONE" ]; then
    echo "[FlashTP] Skipped: not provided"
else
    echo "[FlashTP] Skipped: Invalid or missing flashTP_so given"
    flashTP_so="NONE"
fi

if [ -f "$oeq_so" ]; then
    echo "Using oeq_so: $oeq_so"
    enable_oeq=1
elif [ "$oeq_so" = "NONE" ]; then
    echo "[OEQ] Skipped: not provided"
else
    echo "[OEQ] Skipped: nvalid or missing oeq_so given"
    oeq_so="NONE"
fi

if [ -f "$jet_so" ]; then
    echo "Using jet_so: $jet_so"
    enable_jet=1
elif [ "$jet_so" = "NONE" ]; then
    echo "[Jet] Skipped: not provided"
else
    echo "[Jet] Skipped: invalid or missing jet_so given"
    jet_so="NONE"
fi

# Check if the patch is already applied
if [ -f "$lammps_root/src/pair_e3gnn.cpp" ]; then
    echo "----------------------------------------------------------"
    echo "Seems like given LAMMPS is already patched."
    echo "Try again after removing src/pair_e3gnn.cpp to force patch"
    echo "----------------------------------------------------------"
    echo "Example build commands, under LAMMPS root"
    echo "  mkdir build; cd build"
    echo "  cmake ../cmake -DCMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')"
    echo "  make -j 4"
    exit 0
fi

# Check if OpenMPI exists and if it is CUDA-aware
if command -v ompi_info &> /dev/null; then
    cuda_support=$(ompi_info --parsable --all | grep mpi_built_with_cuda_support:value)
    if [[ -z "$cuda_support" ]]; then
        echo "OpenMPI not found, parallel performance is not optimal"
    elif [[ "$cuda_support" == *"true" ]]; then
        echo "OpenMPI is CUDA aware"
    else
        echo "This system's OpenMPI is not 'CUDA aware', parallel performance is not optimal"
    fi
else
    echo "OpenMPI not found, parallel performance is not optimal"
fi

# The pair styles build against the stock LAMMPS API from stable_2Aug2023 on.
# The comm API gained a size argument in 22 Jul 2025; the ML-IAP path
# (sevenn --use_mliap, pair_style mliap/kk) needs that release or newer with
# the KOKKOS package. Probe the header instead of comparing version strings.
lammps_version=$(grep "#define LAMMPS_VERSION" $lammps_root/src/version.h | awk '{print $3, $4, $5}' | tr -d '"')
lammps_update=$(grep "#define LAMMPS_UPDATE" $lammps_root/src/version.h | cut -d'"' -f2)
# Releases this patch was built and checked on (tests/lammps_tests, d3 and jet/d3 against each other):
# 2Aug2023 update3, 29Aug2024 update4, 22Jul2025 update6, 30Sep2026 update1, feature releases patch_2Sep2026 and
# patch_13Nov2026. Updates within a stable line are bug-fix only, so every update of these lines is treated as verified.
verified_versions=("2 Aug 2023" "29 Aug 2024" "22 Jul 2025" "2 Sep 2026" "30 Sep 2026" "13 Nov 2026")
echo "Verified LAMMPS releases: stable_2Aug2023, stable_29Aug2024, stable_22Jul2025, stable_30Sep2026 (all updates), patch_2Sep2026, patch_13Nov2026"
if [[ ! " ${verified_versions[*]/%/;} " == *" $lammps_version;"* ]]; then
    echo "WARNING: LAMMPS $lammps_version${lammps_update:+ $lammps_update} is not a verified release." >&2
    echo "WARNING: The patch should still apply (no core file is overwritten), but check the build and a run 0 against a verified build." >&2
fi
if grep -q 'forward_comm(class Pair \*, int size' $lammps_root/src/comm.h; then
    echo "Detected LAMMPS $lammps_version: e3gnn, e3gnn/parallel, d3, jet/d3; ML-IAP (mliap/kk) available with PKG_KOKKOS"
else
    echo "Detected LAMMPS $lammps_version: e3gnn, e3gnn/parallel, d3, jet/d3; ML-IAP needs LAMMPS >= 22 Jul 2025 with PKG_KOKKOS"
fi

###########################################
# Backup original LAMMPS source code      #
###########################################

# Create a backup directory if it doesn't exist
backup_dir="$lammps_root/_backups"
mkdir -p $backup_dir

# Copy cmake/CMakeLists.txt from original source as backup
cp $lammps_root/cmake/CMakeLists.txt $backup_dir/CMakeLists.txt

###########################################
# Patch LAMMPS source code: e3gnn         #
###########################################

# 1. Copy pair_e3gnn files to LAMMPS source
cp $SCRIPT_DIR/{pair_e3gnn,pair_e3gnn_parallel}.cpp $lammps_root/src/
cp $SCRIPT_DIR/{pair_e3gnn,pair_e3gnn_parallel}.h $lammps_root/src/
cp $SCRIPT_DIR/graph_stage.h $lammps_root/src/
# Always copy the oEq autograd bridge (pair_e3gnn.cpp has an extern reference to it)
cp $SCRIPT_DIR/pair_e3gnn_oeq_autograd.cpp $lammps_root/src/  # TODO: set this as oeq-specific

# 2. Patch cmake/CMakeLists.txt. Everything is appended, so one block serves
# every LAMMPS release (the CMakeLists.txt layout changed in 22 Jul 2025).
if [ "$d3_support" -ne 0 ]; then
cat >> $lammps_root/cmake/CMakeLists.txt << "EOF"

# --- SevenNet: pair_d3, pair_jet_d3 (CUDA) ---
# Real SASS for Ada (89) and Hopper (90) unless the caller passes -DCMAKE_CUDA_ARCHITECTURES.
# Keep this before find_package(Torch): torch's cuda.cmake sets CMAKE_CUDA_ARCHITECTURES to OFF.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 90)
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
target_sources(lammps PRIVATE ${LAMMPS_SOURCE_DIR}/pair_d3.cu ${LAMMPS_SOURCE_DIR}/pair_jet_d3.cu)
set_target_properties(lammps PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
set_source_files_properties(${LAMMPS_SOURCE_DIR}/pair_d3.cu PROPERTIES COMPILE_OPTIONS "-fmad=false;-O3")
set_source_files_properties(${LAMMPS_SOURCE_DIR}/pair_jet_d3.cu PROPERTIES COMPILE_OPTIONS "-O3;--use_fast_math")
target_link_libraries(lammps PUBLIC CUDA::cudart CUDA::cuda_driver)
EOF
fi
# LAMMPS before 22 Jul 2025 defaults to C++11; libtorch needs 17.
echo "" >> $lammps_root/cmake/CMakeLists.txt
echo "# --- SevenNet: libtorch ---" >> $lammps_root/cmake/CMakeLists.txt
echo "target_compile_features(lammps PUBLIC cxx_std_$cxx_standard)" >> $lammps_root/cmake/CMakeLists.txt
cat >> $lammps_root/cmake/CMakeLists.txt << "EOF"
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
target_link_libraries(lammps PUBLIC "${TORCH_LIBRARIES}")
if(CAFFE2_USE_CUDA)
    target_compile_definitions(lammps PRIVATE SEVENN_E3GNN_CUDA_GRAPH)
endif()
EOF

# Extension libraries are linked as one "-Wl,--no-as-needed,<path>" token each
# (libtorch's own pattern): a Kokkos nvcc_wrapper link line reorders arguments
# and would otherwise put the .so behind LAMMPS's global -Wl,--as-needed.
optional_libs=()
optional_rpaths=()

if [ "$enable_flashTP" -eq 1 ]; then
    # Keep the wrapper beside its core library so $ORIGIN resolves correctly.
    cat >> "$lammps_root/cmake/CMakeLists.txt" <<EOF

if(NOT TARGET sevennet_flashtp)
    add_library(sevennet_flashtp SHARED IMPORTED)
endif()
set_target_properties(sevennet_flashtp PROPERTIES IMPORTED_LOCATION "$flashTP_so")

# Some FlashTP builds keep a dependency on Torch's Python bindings.
set(sevennet_flashtp_torch_libs "")
foreach(torch_lib libtorch_python.so libshm.so)
    if(EXISTS "\${TORCH_INSTALL_PREFIX}/lib/\${torch_lib}")
        list(APPEND sevennet_flashtp_torch_libs "\${TORCH_INSTALL_PREFIX}/lib/\${torch_lib}")
    endif()
endforeach()
EOF
    optional_libs+=("    -Wl,--no-as-needed" "    sevennet_flashtp" '    ${sevennet_flashtp_torch_libs}')
    optional_rpaths+=("$(dirname "$flashTP_so")")
fi

if [ "$enable_oeq" -eq 1 ]; then
    optional_libs+=("    \"-Wl,--no-as-needed,\${CMAKE_CURRENT_LIST_DIR}/oeq/liboeq_stable_cuda_aoti.so\"")
    optional_rpaths+=("\${CMAKE_CURRENT_LIST_DIR}/oeq")
    mkdir -p $lammps_root/cmake/oeq && cp $oeq_so $lammps_root/cmake/oeq/liboeq_stable_cuda_aoti.so && echo "[OEQ] oeq so file copied"
fi

if [ "$enable_jet" -eq 1 ]; then
    optional_libs+=("    \"-Wl,--no-as-needed,\${CMAKE_CURRENT_LIST_DIR}/jet_mlip/libjet_mlip.so\"")
    optional_rpaths+=("\${CMAKE_CURRENT_LIST_DIR}/jet_mlip")
    # symlink, not a copy: rebuilding or upgrading jet_mlip reaches this LAMMPS without re-patching (deploy options live in the .pt)
    mkdir -p $lammps_root/cmake/jet_mlip && ln -sf "$(realpath "$jet_so")" $lammps_root/cmake/jet_mlip/libjet_mlip.so && echo "[Jet] jet so file linked"
fi

if [ ${#optional_libs[@]} -gt 0 ]; then
    rpath_joined=$(IFS=';'; echo "${optional_rpaths[*]}")
    {
        echo ""
        echo "# --- SevenNet: extension libraries ---"
        echo "find_package(Python3 REQUIRED COMPONENTS Development)"
        echo "target_link_libraries(lammps PUBLIC"
        for lib in "${optional_libs[@]}"; do
            echo "$lib"
        done
        echo "    Python3::Python"
        echo ")"
        # lmp too: a "-Wl," token is not a library to CMake, so it adds no rpath
        echo "set_property(TARGET lammps lmp APPEND PROPERTY"
        echo "    BUILD_RPATH \"$rpath_joined\""
        echo ")"
    } >> $lammps_root/cmake/CMakeLists.txt
    echo "[Optional] CMakeLists.txt is patched"
fi


###########################################
# Patch LAMMPS source code: d3            #
###########################################

if [ "$d3_support" -ne 0 ]; then

# Copy pair_d3 files to LAMMPS source (the CMake part was appended above)
cp $SCRIPT_DIR/pair_d3.cu $lammps_root/src/
cp $SCRIPT_DIR/pair_d3.h $lammps_root/src/
cp $SCRIPT_DIR/pair_d3_pars.h $lammps_root/src/
# pair_style jet/d3: same parameter table (pair_d3_pars.h)
cp $SCRIPT_DIR/pair_jet_d3.cu $lammps_root/src/
cp $SCRIPT_DIR/pair_jet_d3.h $lammps_root/src/

fi

###########################################
# Print changes and backup file locations #
###########################################

# Print changes and backup file locations
echo "Changes made:"
echo "  - Original cmake/CMakeLists.txt is in {lammps_root}/_backups"
echo "  - Copied contents of pair_e3gnn to $lammps_root/src/"
echo "  - Patched CMakeLists.txt: include LibTorch, CXX_STANDARD $cxx_standard"
echo
if [ "$enable_flashTP" -eq 1 ]; then
    echo "  - Patched CMakeLists.txt: link FlashTP from $flashTP_so"
    echo
fi
if [ "$enable_oeq" -eq 1 ]; then
    echo "  - Copied oeq .so to $lammps_root/cmake/oeq/"
    echo "  - Copied pair_e3gnn_oeq_autograd.cpp to $lammps_root/src/"
    echo "  - Patched CMakeLists.txt: link liboeq_stable_cuda_aoti.so"
    echo
fi
if [ "$enable_jet" -eq 1 ]; then
    echo "  - Copied jet .so to $lammps_root/cmake/jet_mlip/"
    echo "  - Patched CMakeLists.txt: link libjet_mlip.so"
    echo
fi
if [ "$d3_support" -ne 0 ]; then
    echo "  - Copied contents of pair_d3 and pair_jet_d3 to $lammps_root/src/"
    echo "  - Patched CMakeLists.txt: include CUDA"
    echo
fi
# Provide example cmake command to the user
echo "Example build commands, under LAMMPS root"
echo "  mkdir build; cd build"
echo "  cmake ../cmake -DCMAKE_PREFIX_PATH=$(python -c 'import torch;print(torch.utils.cmake_prefix_path)')"
echo "  make -j 4"

exit 0
