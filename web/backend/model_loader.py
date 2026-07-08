import os
import torch
import torch.nn as nn
import torchvision.models as torchvision_models
from backend.calibration import TemperatureScaler

class ModelManager:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ModelManager, cls).__new__(cls, *args, **kwargs)
            cls._instance.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cls._instance.validator_model = None
            cls._instance.disease_model = None
            cls._instance.temp_scaler = None
            cls._instance.learned_temperature = None
            cls._instance.validator_class_names = ["chest", "non_chest"]
            cls._instance.loaded = False
        return cls._instance

    def load_models(self, models_dir="models"):
        if self.loaded:
            return

        validator_path = os.path.join(models_dir, "best_validator.pth")
        disease_path = os.path.join(models_dir, "best_densenet121.pth")
        scaler_path = os.path.join(models_dir, "temperature_scaler.pth")

        # Verify existence
        for p in [validator_path, disease_path, scaler_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Required model checkpoint not found: {p}")

        # 1. Load Validator Model (ResNet18)
        self.validator_model = torchvision_models.resnet18(weights=None)
        in_feat = self.validator_model.fc.in_features
        self.validator_model.fc = nn.Linear(in_feat, 2)
        v_ckpt = torch.load(validator_path, map_location=self.device)
        self.validator_model.load_state_dict(v_ckpt["model_state_dict"])
        self.validator_model.to(self.device)
        self.validator_model.eval()
        self.validator_class_names = v_ckpt.get("class_names", ["chest", "non_chest"])

        # 2. Load Disease Detection Model (DenseNet121)
        self.disease_model = torchvision_models.densenet121(weights=None)
        num_features = self.disease_model.classifier.in_features
        self.disease_model.classifier = nn.Linear(num_features, 2)
        d_ckpt = torch.load(disease_path, map_location=self.device)
        self.disease_model.load_state_dict(d_ckpt["model_state_dict"])
        self.disease_model.to(self.device)
        self.disease_model.eval()

        # 3. Load Temperature Scaler
        self.temp_scaler = TemperatureScaler().to(self.device)
        t_ckpt = torch.load(scaler_path, map_location=self.device)
        self.temp_scaler.load_state_dict(t_ckpt["temperature_state_dict"])
        self.temp_scaler.eval()
        self.learned_temperature = float(t_ckpt["temperature"])

        self.loaded = True
        print(f"All models successfully loaded on device: {self.device}")

# Global singleton instance
model_manager = ModelManager()
