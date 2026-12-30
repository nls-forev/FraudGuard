import json
import os

from from_root import from_root
from onnxruntime import InferenceSession

from src.constants import MODEL_FILE_NAME

# from src.data_access.aws_sagemaker import BucketOperations
from src.entity.artifact_entity import ChampionBundle
from src.logger import logging
from src.utils.main_utils import extract_tar, load_object


def load_champion_bundle() -> ChampionBundle:
    try:
        # bucket_ops = BucketOperations()

        # local_path_model, local_path_preprocessor, local_path_metrics = (
        #     bucket_ops.download_champion_artifacts()
        # )

        local_path_model = from_root() / "model" / "model.onnx"
        local_path_preprocessor = from_root() / "model" / "preprocessor.pkl"
        local_path_metrics = from_root() / "model" / "metrics.json"

        # extract_dir = os.path.dirname(local_path_model)
        # model_path = os.path.join(extract_dir, MODEL_FILE_NAME)

        # extract_tar(local_path_model.as_posix(), extract_dir)
        # logging.info(f"Extracted model at path: {extract_dir}")

        preprocessor = load_object(local_path_preprocessor)
        logging.info(f"loaded preprocessor from path: {local_path_preprocessor}")

        with open(local_path_metrics, "r") as f:
            metrics = json.load(f)

        logging.info(f"loaded metrics from path: {local_path_metrics}")

        return ChampionBundle(
            model=InferenceSession(
                local_path_model, providers=["CPUExecutionProvider"]
            ),
            preprocessor=preprocessor,
            metrics=metrics,
        )

    except Exception as e:
        raise e
