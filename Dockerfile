# CPU image for standalone inference on new molecules.
# Training the D-MPNN needs a GPU; use a CUDA base image and the matching torch build for that.
FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir torch-geometric rdkit lightgbm scikit-learn numpy pandas scipy matplotlib seaborn

COPY s0_config.py s3_baseline.py s1_split.py s2_metrics.py s4_dmpnn.py s5_training.py \
     s6_stacking.py s7_inference.py ./
COPY outputs/model/inference_bundle.pt outputs/model/inference_bundle.pt

ENTRYPOINT ["python", "s7_inference.py", "--bundle", "outputs/model/inference_bundle.pt", "--device", "cpu"]
# Example:
#   docker run --rm -v "$PWD":/data <image> --in /data/compounds.csv --smiles-col smiles --out /data/predictions.csv
