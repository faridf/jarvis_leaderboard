# Full v2.2 | generative crystal reconstruction from text powder diffraction

This experimental model generates a cell and atomic sites from a reduced formula and diffraction peaks. It emits six scalar CSV ZIPs and one escaped POSCAR CSV ZIP. All measurements come from the generated lattice. No template retrieval, boosted trees, external crystal data or record identifiers enter the predictor. No official score is claimed.

## Run

Use Python 3.10.19 with the packages in requirements.txt. Set PYTHON to the Python executable if needed. Use a new output directory.

    sh run.sh example.json demo --expected 2
    sh run.sh prompts.json predictions

The latter expects 8,152 input records. Supply a JSON array with unique string id, input and optional instruction only. Exclude labels. See example.json for synthetic inputs. Formulas use element symbols and optional integral counts with at most 20 atoms per reduced formula. Use 1 to 20 ordered angle/intensity pairs in degrees and normalized relative intensities. Preserve the prompt order. The scripts run one CPU thread. The generated private_progress subdirectory supports interruption recovery. Do not distribute it. Compare the decompressed CSV content rather than archive timestamps. The Dockerfile is provided for review and has not been tested.

## How the model works

1. generator.py uses a trained transformer and a conditional neural decoder to infer diffraction indices, cell symmetry, volume and length distributions. It samples reflection assignments with seed 127, solves for reciprocal metrics and refines the positive-definite proposals against peak positions. generator.npz contains trained network parameters and training-derived subspaces and priors.
2. basis.py uses eight trained neural networks to score primitive lattice vectors. run.py combines this with geometric and diffraction evidence, then completes the chosen primitive direction into a right-handed integer basis with determinant one. The actual first vector length is used. A fallback for empty proposal sets estimates a from the neural distribution and assumes equal remaining edges based on a volume prior. The other edges and angle conventions are approximate.
3. sites.py learns formula multiplicity and an autoregressive distribution over fractional coordinates on 48 bins per axis. Its gated recurrent unit conditions each atom on composition, peaks, cell, element, position in the sequence and previously generated coordinates. Element counts are constrained by predicted multiplicity and the supplied formula. The first atom fixes the arbitrary origin. Training uses the 62,374 FIT rows in NumPy default_rng(42).permutation(73374)[8000:-3000], seed 37, ten epochs. The included training portion of sites.py requires the original private training cache and unrounded training lattice references. Only inference requires no local training assets. Upstream networks are provided as frozen numerical checkpoints.
4. The model samples 48 coordinate sequences per cell with a fixed seed. Half receive continuous perturbations. An approximate scattering residual and periodic distance penalty rank samples. If all sampled structures contain close pairs, one neural sample receives a deterministic periodic grid repair, keeping sites with 1.15 angstrom clearance and otherwise seeking a nearby safe position. The scattering surrogate uses atomic numbers and one matching reflection per peak. This is not a full powder simulation or a guarantee of physical stability.
5. A single generated structure supplies direct coordinates, atom types and the lattice matrix. The six scalar outputs are calculated from that matrix. No official target values are needed.

## Development evidence

Historical v2 results before site corrections follow. The previously examined first 500 records of the training permutation were reconstructed from prompt-only inputs. All 500 passed two independent POSCAR parsers and checks for formula, periodic duplicates and agreement with scalar outputs. There were 3,807 sites and zero contacts below 0.75 angstrom. Mean absolute errors were 0.247651, 0.573962 and 0.586686 angstrom for a, b and c and 12.747, 15.838 and 18.689 degrees for alpha, beta and gamma. Coordinate accuracy was not measured. These results do not demonstrate the prize threshold. This is a new pipeline, distinct from the original EQ3 and Prompt v1.
