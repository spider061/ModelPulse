from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any, Tuple

class ModelAdapter(ABC):
    """
    The universal interface for all models in Model Pulse.
    Any model we want to monitor MUST implement these exact methods.
    """
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Return class predictions."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return prediction probabilities."""
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        """Return model info: version, task type, expected features, etc."""
        pass

    @abstractmethod
    def validate_input(self, X: pd.DataFrame) -> Tuple[bool, str]:
        """Check if incoming data matches what the model expects."""
        pass
