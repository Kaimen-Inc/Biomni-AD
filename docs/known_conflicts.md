# Known Package Conflicts in Biomni

This file lists Python packages that have upstream dependency or metadata conflicts with the default Biomni environment.
Packages whose conflicts are strictly metadata-only (`langchain-aws`, `pytdc`) are installed with `--no-deps` in `Dockerfile` and verified by `docker/prune-build-tools.sh`.
Packages with genuine runtime incompatibilities (`hyperimpute`, `cnvkit`, `panhumanpy`) are not installed by default and require a separate environment.

## Packages

### 1. hyperimpute
- Not installed by default due to dependency conflicts with the main environment.
- If you need imputation tools that require this package, install it manually in a separate environment or with caution.

### 2. langchain_aws
- Needed for Amazon Bedrock support.
- `langchain-aws==0.2.30` caps `numpy<2` on Python 3.11 in its wheel metadata even though `ChatBedrock` and `ChatBedrockConverse` do not use NumPy 1.x APIs.
- The Docker image installs `langchain-aws==0.2.30` with `--no-deps` once `boto3`, `langchain-core`, and `pydantic` are already solved in the environment, and `docker/prune-build-tools.sh` verifies the import during build.

### 3. pytdc and rdkit-pypi
- `pytdc==0.4.0` declares the deprecated `rdkit-pypi` wheel in its metadata.
- Installing `rdkit-pypi==2022.9.5` (compiled against NumPy 1.x) alongside `rdkit==2025.3.5` (compiled against NumPy 2.x) overwrites `site-packages/rdkit/` and breaks RDKit C++ extensions under `numpy==2.1.0`.
- The environment manifests pin `rdkit==2025.3.5` only, `Dockerfile` installs `pytdc==0.4.0` with `--no-deps`, and `docker/prune-build-tools.sh` fails the build if `rdkit-pypi` is co-installed or if `rdkit.Chem` fails a functional SMILES check.

### 4. cnvkit
- **Environment Requirement**: Requires Python 3.10 environment (`bio_env_py310.yml`)
- **Function**: Supports the `analyze_copy_number_purity_ploidy_and_focal_events` function
- **Why Separate Environment**: cnvkit has strict dependency requirements that conflict with newer Python versions and other packages in the main Biomni environment.
  Python 3.10 provides the optimal compatibility for cnvkit and its dependencies, ensuring reliable copy number variation analysis, purity estimation, ploidy detection, and focal event identification.
- **Installation**: Use `conda env create -f bio_env_py310.yml` to create the dedicated environment

### 5. panhumanpy
- **Environment Requirement**: Requires its own dedicated environment due to specific dependency constraints
- **Function**: Supports the `annotate_celltype_with_panhumanpy` function for automated cell type annotation in scRNA-seq data
- **Why Separate Environment**: panhumanpy has strict version requirements including:
  - TensorFlow 2.17 (specific version)
  - scikit-learn 1.6.0 (specific version)
  - Python >=3.9 but optimized for Python 3.12
  - These version constraints conflict with the main Biomni environment and other packages
- **Installation**: Install in a separate conda environment with the exact versions specified in the package requirements

---

If you encounter other package conflicts, please add them to this file or open an issue.
