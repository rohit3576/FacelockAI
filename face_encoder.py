import insightface
import numpy as np


class FaceEncoder:
    """
    FaceEncoder uses ArcFace (InsightFace) to extract
    normalized facial embeddings from webcam frames.
    """

    def __init__(self):
        # Initialize InsightFace model
        self.app = insightface.app.FaceAnalysis(
            name="buffalo_l",                   # ArcFace model
            providers=["CPUExecutionProvider"]  # CPU-only (stable)
        )

        # Prepare model (ctx_id=0 means CPU)
        self.app.prepare(ctx_id=0)

    def encode(self, frame):
        """
        Takes a BGR image frame (OpenCV format)
        Returns:
            - 512-D normalized embedding (numpy array)
            - None if no face detected
        """

        # Detect faces
        faces = self.app.get(frame)

        if not faces:
            return None

        # Select the largest detected face (closest to camera)
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])
        )

        # ArcFace gives normalized embedding by default
        embedding = face.normed_embedding

        return embedding
