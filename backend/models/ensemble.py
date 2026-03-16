#!/usr/bin/env python3
"""
6-Backbone Ensemble AI Model for Baby Cry Classification & Pulmonary Detection

ORIGINAL TRAINED MODELS (Exact from training):
1. DistilHuBERT (ntu-exmusic/distilhubert) - Primary cry pattern detection
2. AST (MIT/ast-finetuned-audioset) - Audio spectrogram analysis for respiratory sounds
3. Wav2Vec2 (facebook/wav2vec2-base) - Best for cry vocalization fine-tuning
4. WavLM (microsoft/wavlm-base) - Noise-robust cry detection
5. YAMNet (TensorFlow Hub) - General audio event detection
6. PANNs CNN14 (custom) - Pulmonary/respiratory sound detection

All models trained on baby cry (12 classes) and pulmonary (8 classes) tasks.
Trained weights loaded from: trained_classifiers/{cry,pulmonary}/*.pt

Architecture: Weighted Ensemble Voting
"""

import os
import sys
import time
import asyncio
import logging
from typing import Dict, Optional, Any, List, Tuple
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# ─── Startup diagnostics ───
def _print_env_info():
    """Print environment info to help debug model loading failures."""
    print(f"  Python: {sys.version}")
    try:
        import transformers
        print(f"  transformers: {transformers.__version__}")
    except ImportError:
        print("  transformers: NOT INSTALLED")
    except Exception as e:
        print(f"  transformers: ERROR ({e})")
    try:
        import tokenizers
        print(f"  tokenizers: {tokenizers.__version__}")
    except ImportError:
        print("  tokenizers: NOT INSTALLED (required by transformers)")
    try:
        import safetensors
        print(f"  safetensors: {safetensors.__version__}")
    except ImportError:
        print("  safetensors: NOT INSTALLED (recommended)")

_print_env_info()


class EnsembleModel:
    """
    6-Backbone Ensemble model for robust baby cry and pulmonary classification.
    
    Uses weighted voting across all models for maximum accuracy.
    Each model contributes votes weighted by its confidence and domain expertise.
    """
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.processors = {}
        self.classifiers = {}
        self.is_initialized = False
        
        # Model configurations - ORIGINAL TRAINED MODELS
        self.model_configs = {
            "distilhubert": {
                "name": "ntu-exmusic/distilhubert",
                "type": "huggingface",
                "hidden_size": 768,
                "cry_weight": 1.0,        # Primary for cry
                "pulmonary_weight": 0.6,
                "description": "DistilHuBERT - efficient speech encoder"
            },
            "ast": {
                "name": "MIT/ast-finetuned-audioset-10-10-0.4593",
                "type": "huggingface",
                "hidden_size": 768,
                "cry_weight": 0.8,
                "pulmonary_weight": 0.9,  # Good for audio event detection
                "description": "AST (Audio Spectrogram Transformer)"
            },
            "wav2vec2": {
                "name": "facebook/wav2vec2-base",
                "type": "huggingface",
                "hidden_size": 768,
                "cry_weight": 0.95,       # Excellent for cry vocalization
                "pulmonary_weight": 0.7,
                "description": "Wav2Vec2 - self-supervised speech patterns"
            },
            "wavlm": {
                "name": "microsoft/wavlm-base",
                "type": "huggingface",
                "hidden_size": 768,
                "cry_weight": 0.9,        # Noise-robust cry detection
                "pulmonary_weight": 0.75,
                "description": "WavLM - noise-robust audio understanding"
            },
            "yamnet": {
                "name": "yamnet",
                "type": "tensorflow",
                "hidden_size": 1024,
                "cry_weight": 0.7,
                "pulmonary_weight": 0.65,
                "description": "YAMNet - general acoustic event detection"
            },
            "panns": {
                "name": "panns_cnn14",
                "type": "custom",
                "hidden_size": 2048,
                "cry_weight": 0.6,
                "pulmonary_weight": 1.0,  # Best for pulmonary sounds
                "description": "PANNs CNN14 - acoustic event detection"
            }
        }
        
        # Cry class mappings - MATCHES trained_classifiers/cry/*.pt (12 classes)
        # These labels match the training data folder-to-label mapping
        self.cry_classes = [
            "hungry",
            "pain",
            "sleepy",
            "discomfort",
            "belly_pain",
            "burping",
            "cold_hot",
            "scared",
            "lonely",
            "tired",
            "normal",
            "pathological"
        ]
        
        # Pulmonary class mappings - MATCHES trained_classifiers/pulmonary/*.pt (8 classes)
        self.pulmonary_classes = [
            "normal",
            "wheeze",
            "crackle",
            "stridor",
            "rhonchi",
            "bronchiolitis",
            "pneumonia",
            "asthma"
        ]
    
    # ── Retry settings for model downloads ──
    MAX_RETRIES = 3
    RETRY_DELAYS = [5, 15, 30]  # seconds between retries
    
    async def initialize(self):
        """Initialize all 6 backbone models in the ensemble"""
        print("  Loading 6-backbone ensemble models...")
        print(f"  Device: {self.device}")
        
        # Pre-check: is transformers usable?
        self._check_transformers_health()
        
        # Load all HuggingFace transformer models via consolidated loader
        hf_models = {
            "distilhubert": self.model_configs["distilhubert"]["name"],
            "ast":          self.model_configs["ast"]["name"],
            "wav2vec2":     self.model_configs["wav2vec2"]["name"],
            "wavlm":        self.model_configs["wavlm"]["name"],
        }
        for key, model_name in hf_models.items():
            config = self.model_configs[key]
            await self._load_transformer_model(
                key, model_name,
                config["hidden_size"],
                config["cry_weight"],
                config["pulmonary_weight"],
            )
        
        # Special loaders
        await self._load_yamnet()
        await self._load_panns()
        
        # Count successful loads
        loaded = sum(1 for m in ["distilhubert", "ast", "wav2vec2", "wavlm", "yamnet", "panns"] 
                     if self.models.get(m) is not None)
        print(f"  Loaded {loaded}/6 backbone models")
        
        if loaded < 2:
            print("  [!] WARNING: Very few models loaded. The ensemble will be unreliable.")
            print("      Fix: pip install --upgrade transformers>=4.40.0 tokenizers safetensors")
            if sys.version_info >= (3, 13):
                print("      Note: Python 3.13 has known compatibility issues with ML libraries.")
                print("      Consider using Python 3.11 or 3.12 for best results.")
        
        # Load trained classifier weights if available
        await self._load_trained_weights()
        
        self.is_initialized = True
    
    def _check_transformers_health(self):
        """Validate that the transformers library can actually load models."""
        try:
            from transformers import AutoModel, AutoFeatureExtractor
            print("  [OK] transformers health check passed")
        except ImportError as e:
            print(f"  [!] transformers health check FAILED: {e}")
            print("      This usually means the package is corrupted or incompatible.")
            print("      Fix: pip install --upgrade --force-reinstall transformers>=4.40.0 tokenizers safetensors")
        except Exception as e:
            print(f"  [!] transformers health check error: {e}")
    
    async def _load_trained_weights(self):
        """Load pre-trained classifier weights from saved files"""
        import os
        
        # Possible locations for trained weights
        weight_dirs = [
            Path(__file__).parent / "trained_weights",
            Path(__file__).parent / "trained_weights" / "cry",
            Path(__file__).parent / "trained_weights" / "pulmonary",
            Path("D:/projects/cry analysuis/trained_classifiers/cry"),
            Path("D:/projects/cry analysuis/trained_classifiers/pulmonary"),
            Path("D:/projects/cry analysuis/baby_cry_diagnostic/backend/models/trained_weights"),
        ]
        
        loaded_count = 0
        
        for weight_dir in weight_dirs:
            if weight_dir.exists():
                for classifier_file in weight_dir.glob("*.pt"):
                    name = classifier_file.stem
                    if name in self.classifiers:
                        try:
                            state_dict = torch.load(classifier_file, map_location=self.device)
                            # Handle both direct state_dict and wrapped state_dict
                            if 'classifier_state_dict' in state_dict:
                                self.classifiers[name].load_state_dict(state_dict['classifier_state_dict'])
                            else:
                                self.classifiers[name].load_state_dict(state_dict)
                            loaded_count += 1
                            print(f"    [LOAD] {name} weights from {classifier_file.name}")
                        except Exception as e:
                            print(f"    [!] Failed to load {name}: {e}")
        
        if loaded_count > 0:
            print(f"  Loaded {loaded_count} trained classifier weights")
        else:
            print("  [!] No trained weights found - using random initialization")
            print("      Run: python train_6backbone_ensemble.py --epochs 20")
    
    async def _load_transformer_model(self, key: str, model_name: str,
                                       hidden_size: int, cry_weight: float,
                                       pulmonary_weight: float):
        """Consolidated loader for all HuggingFace transformer backbone models.
        
        Handles: DistilHuBERT, AST, Wav2Vec2, WavLM (and the YAMNet fallback).
        Includes retry logic with exponential back-off for network failures.
        """
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                from transformers import AutoModel, AutoFeatureExtractor
                
                print(f"    Loading {key} from {model_name}... (attempt {attempt}/{self.MAX_RETRIES})")
                
                self.processors[key] = AutoFeatureExtractor.from_pretrained(model_name)
                self.models[key] = AutoModel.from_pretrained(
                    model_name, trust_remote_code=True
                ).to(self.device)
                self.models[key].eval()
                
                # Cry classification head
                self.classifiers[f"{key}_cry"] = nn.Sequential(
                    nn.Linear(hidden_size, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, len(self.cry_classes))
                ).to(self.device)
                
                # Pulmonary classification head
                self.classifiers[f"{key}_pulmonary"] = nn.Sequential(
                    nn.Linear(hidden_size, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, len(self.pulmonary_classes))
                ).to(self.device)
                
                print(f"    [OK] {key} loaded (cry_weight={cry_weight}, pulm_weight={pulmonary_weight})")
                return  # success
                
            except ImportError as e:
                # Import errors won't be fixed by retrying
                print(f"    [!] {key} failed (import): {e}")
                print("        Fix: pip install --upgrade transformers>=4.40.0 tokenizers safetensors")
                self.models[key] = None
                return
                
            except Exception as e:
                is_network_error = any(kw in str(e).lower() for kw in [
                    "connection", "timeout", "resolve", "network", "ssl",
                    "urlopen", "http", "socket", "remote",
                ])
                
                if is_network_error and attempt < self.MAX_RETRIES:
                    delay = self.RETRY_DELAYS[attempt - 1]
                    print(f"    [!] {key} download failed (attempt {attempt}): {e}")
                    print(f"        Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    print(f"    [!] {key} failed: {type(e).__name__}: {e}")
                    self.models[key] = None
                    return
    
    async def _load_yamnet(self):
        """Load YAMNet model with classification heads.
        
        YAMNet requires TensorFlow which does NOT support Python 3.13+.
        Falls back to a Wav2Vec2-based replacement via the consolidated loader.
        """
        # --- Attempt 1: Native TensorFlow YAMNet (only on Python < 3.13) ---
        if sys.version_info < (3, 13):
            try:
                import tensorflow_hub as hub
                import tensorflow as tf
                print("    Loading native YAMNet from TensorFlow Hub...")
                yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')
                self.models["yamnet"] = yamnet_model
                actual_hidden_size = 1024
                self.classifiers["yamnet_cry"] = nn.Sequential(
                    nn.Linear(actual_hidden_size, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, len(self.cry_classes))
                ).to(self.device)
                self.classifiers["yamnet_pulmonary"] = nn.Sequential(
                    nn.Linear(actual_hidden_size, 256),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(256, len(self.pulmonary_classes))
                ).to(self.device)
                print("    [OK] YAMNet (TensorFlow) loaded (cry_weight=0.7, pulm_weight=0.65)")
                return
            except Exception as e:
                print(f"    [!] Native YAMNet unavailable: {e}")
        else:
            print("    [!] YAMNet: TensorFlow not supported on Python 3.13+, using fallback")
        
        # --- Attempt 2: Wav2Vec2 fallback via consolidated loader ---
        print("    Loading YAMNet fallback (Wav2Vec2)...")
        await self._load_transformer_model(
            "yamnet", "facebook/wav2vec2-base",
            hidden_size=768,
            cry_weight=self.model_configs["yamnet"]["cry_weight"],
            pulmonary_weight=self.model_configs["yamnet"]["pulmonary_weight"],
        )
    
    async def _load_panns(self):
        """Load PANNs CNN14 - best for pulmonary/respiratory sounds"""
        try:
            # PANNs CNN14 architecture
            class CNN14(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv_block1 = self._conv_block(1, 64)
                    self.conv_block2 = self._conv_block(64, 128)
                    self.conv_block3 = self._conv_block(128, 256)
                    self.conv_block4 = self._conv_block(256, 512)
                    self.conv_block5 = self._conv_block(512, 1024)
                    self.conv_block6 = self._conv_block(1024, 2048)
                    self.fc = nn.Linear(2048, 2048)
                    
                def _conv_block(self, in_ch, out_ch):
                    return nn.Sequential(
                        nn.Conv2d(in_ch, out_ch, 3, padding=1),
                        nn.BatchNorm2d(out_ch),
                        nn.ReLU(),
                        nn.Conv2d(out_ch, out_ch, 3, padding=1),
                        nn.BatchNorm2d(out_ch),
                        nn.ReLU(),
                        nn.AvgPool2d(2)
                    )
                    
                def forward(self, x):
                    # x: (batch, 1, freq, time)
                    x = self.conv_block1(x)
                    x = self.conv_block2(x)
                    x = self.conv_block3(x)
                    x = self.conv_block4(x)
                    x = self.conv_block5(x)
                    x = self.conv_block6(x)
                    x = torch.mean(x, dim=(2, 3))  # Global avg pool
                    x = self.fc(x)
                    return x
            
            hidden_size = self.model_configs["panns"]["hidden_size"]
            
            self.models["panns"] = CNN14().to(self.device)
            self.models["panns"].eval()
            
            # Cry classification head
            self.classifiers["panns_cry"] = nn.Sequential(
                nn.Linear(hidden_size, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, len(self.cry_classes))
            ).to(self.device)
            
            # Pulmonary classification head (primary use case)
            self.classifiers["panns_pulmonary"] = nn.Sequential(
                nn.Linear(hidden_size, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, len(self.pulmonary_classes))
            ).to(self.device)
            
            print("    [OK] PANNs CNN14 loaded (cry_weight=0.6, pulm_weight=1.0)")
            
        except Exception as e:
            print(f"    [!] PANNs failed: {e}")
            self.models["panns"] = None
    
    async def predict(self, waveform: np.ndarray, sample_rate: int = 16000, 
                      task: str = "cry") -> Dict[str, Any]:
        """
        Run weighted ensemble prediction across all 6 backbone models.
        
        Args:
            waveform: Audio waveform as numpy array
            sample_rate: Sample rate (default 16kHz)
            task: "cry" for cry classification, "pulmonary" for respiratory detection
        
        Returns:
            Dictionary with classification results from weighted voting
        """
        if not self.is_initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")
        
        # Ensure correct format
        if waveform.dtype != np.float32:
            waveform = waveform.astype(np.float32)
        
        # Normalize
        if np.max(np.abs(waveform)) > 1.0:
            waveform = waveform / 32768.0
        
        # Get predictions from all available models
        all_predictions = []
        model_results = {}
        
        # Collect predictions from each model
        models_to_try = [
            ("distilhubert", self._predict_transformer),
            ("ast", self._predict_transformer),
            ("wav2vec2", self._predict_transformer),
            ("wavlm", self._predict_transformer),
            ("yamnet", self._predict_yamnet_model),
            ("panns", self._predict_panns_model),
        ]
        
        for model_name, predict_fn in models_to_try:
            if self.models.get(model_name) is not None:
                try:
                    result = await predict_fn(model_name, waveform, sample_rate, task)
                    if result:
                        weight = self.model_configs[model_name].get(f"{task}_weight", 0.5)
                        all_predictions.append({
                            "model": model_name,
                            "label": result["label"],
                            "confidence": result["confidence"],
                            "weight": weight,
                            "weighted_score": result["confidence"] * weight,
                            "scores": result.get("all_scores", {})
                        })
                        model_results[model_name] = result
                except Exception as e:
                    print(f"    [!] {model_name} prediction failed: {e}")
        
        if not all_predictions:
            return {
                "label": "unknown",
                "confidence": 0.0,
                "model": "none",
                "all_scores": {},
                "ensemble_votes": {}
            }
        
        # Weighted voting
        classes = self.cry_classes if task == "cry" else self.pulmonary_classes
        vote_scores = defaultdict(float)
        vote_weights = defaultdict(float)
        
        for pred in all_predictions:
            label = pred["label"]
            weighted_vote = pred["weighted_score"]
            vote_scores[label] += weighted_vote
            vote_weights[label] += pred["weight"]
            
            # Also add scores from individual class predictions
            for cls, score in pred["scores"].items():
                if cls in classes:
                    weight = pred["weight"]
                    vote_scores[cls] += score * weight
                    vote_weights[cls] += weight
        
        # Normalize votes
        final_scores = {}
        for cls in vote_scores:
            if vote_weights[cls] > 0:
                final_scores[cls] = vote_scores[cls] / vote_weights[cls]
            else:
                final_scores[cls] = 0.0
        
        # Get winning class
        if final_scores:
            winning_label = max(final_scores.keys(), key=lambda k: final_scores[k])
            winning_confidence = final_scores[winning_label]
        else:
            winning_label = "unknown"
            winning_confidence = 0.0
        
        # Determine which model contributed most
        best_model = max(all_predictions, key=lambda p: p["weighted_score"])["model"]
        
        return {
            "label": winning_label,
            "confidence": float(winning_confidence),
            "model": f"Ensemble (6-backbone, primary: {best_model})",
            "all_scores": final_scores,
            "ensemble_votes": {p["model"]: {"label": p["label"], "confidence": p["confidence"]} 
                              for p in all_predictions},
            "models_used": len(all_predictions),
            "task": task
        }
    
    async def _predict_transformer(self, model_name: str, waveform: np.ndarray, 
                                   sample_rate: int, task: str) -> Optional[Dict]:
        """Generic prediction for transformer models (DistilHuBERT, Wav2Vec2, WavLM)"""
        with torch.no_grad():
            processor = self.processors.get(model_name)
            model = self.models.get(model_name)
            
            if processor is None or model is None:
                return None
            
            # Process audio
            inputs = processor(
                waveform,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            
            # Select classifier based on task
            classifier_name = f"{model_name}_{task}"
            classifier = self.classifiers.get(classifier_name)
            
            if classifier is None:
                return None
            
            # Classify
            logits = classifier(embeddings)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            
            # Get classes
            classes = self.cry_classes if task == "cry" else self.pulmonary_classes
            top_idx = np.argmax(probs)
            
            return {
                "label": classes[top_idx],
                "confidence": float(probs[top_idx]),
                "all_scores": {c: float(p) for c, p in zip(classes, probs)}
            }
    
    async def _predict_yamnet_model(self, model_name: str, waveform: np.ndarray,
                                     sample_rate: int, task: str) -> Optional[Dict]:
        """Prediction for YAMNet model (using Wav2Vec2 fallback due to TF compatibility)"""
        with torch.no_grad():
            processor = self.processors.get("yamnet")
            model = self.models.get("yamnet")
            
            if processor is None or model is None:
                return None
            
            # Process audio
            inputs = processor(
                waveform,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            
            # Select classifier based on task
            classifier_name = f"yamnet_{task}"
            classifier = self.classifiers.get(classifier_name)
            
            if classifier is None:
                return None
            
            # Classify
            logits = classifier(embeddings)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            
            # Get classes
            classes = self.cry_classes if task == "cry" else self.pulmonary_classes
            top_idx = np.argmax(probs)
            
            return {
                "label": classes[top_idx],
                "confidence": float(probs[top_idx]),
                "all_scores": {c: float(p) for c, p in zip(classes, probs)}
            }
    
    async def _predict_panns_model(self, model_name: str, waveform: np.ndarray,
                                    sample_rate: int, task: str) -> Optional[Dict]:
        """Prediction for PANNs CNN14 model"""
        import librosa
        
        model = self.models.get("panns")
        if model is None:
            return None
        
        with torch.no_grad():
            # Compute mel spectrogram
            if sample_rate != 16000:
                waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000)
            
            mel_spec = librosa.feature.melspectrogram(
                y=waveform, sr=16000, n_mels=128, fmax=8000
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Prepare input
            mel_tensor = torch.tensor(mel_spec_db, dtype=torch.float32)
            mel_tensor = mel_tensor.unsqueeze(0).unsqueeze(0).to(self.device)  # (1, 1, freq, time)
            
            # Get embeddings
            embeddings = model(mel_tensor)
            
            # Classify
            classifier_name = f"panns_{task}"
            classifier = self.classifiers.get(classifier_name)
            
            if classifier is None:
                return None
            
            logits = classifier(embeddings)
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            
            classes = self.cry_classes if task == "cry" else self.pulmonary_classes
            top_idx = np.argmax(probs)
            
            return {
                "label": classes[top_idx],
                "confidence": float(probs[top_idx]),
                "all_scores": {c: float(p) for c, p in zip(classes, probs)}
            }
    
    async def predict_both(self, waveform: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        """
        Run both cry and pulmonary predictions.
        
        Returns combined results for display in UI.
        """
        cry_result = await self.predict(waveform, sample_rate, task="cry")
        pulmonary_result = await self.predict(waveform, sample_rate, task="pulmonary")
        
        return {
            "cry": cry_result,
            "pulmonary": pulmonary_result,
            "models_loaded": sum(1 for m in self.models.values() if m is not None),
            "device": str(self.device)
        }
    
    async def predict_auto(self, waveform: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        """
        Automatically detect audio type and classify appropriately.
        
        Runs BOTH cry and pulmonary classifiers:
        - If pulmonary classifier has higher confidence → return respiratory sound (wheeze, rhonchi, etc.)
        - If cry classifier has higher confidence → return baby cry type
        
        This ensures respiratory sounds like rhonchi are correctly identified.
        """
        # Run both classifiers
        cry_result = await self.predict(waveform, sample_rate, task="cry")
        pulmonary_result = await self.predict(waveform, sample_rate, task="pulmonary")
        
        cry_conf = cry_result.get("confidence", 0.0)
        pulm_conf = pulmonary_result.get("confidence", 0.0)
        
        # Respiratory sounds that should override cry classification
        respiratory_sounds = {"wheeze", "rhonchi", "crackle", "stridor", "coarse_crackle", 
                             "fine_crackle", "mixed", "mixed_crackle_wheeze"}
        
        pulm_label = pulmonary_result.get("label", "normal")
        
        # Decision logic:
        # 1. If pulmonary detects a respiratory sound (not "normal") with good confidence → use pulmonary
        # 2. If pulmonary confidence significantly higher (>0.15 difference) → use pulmonary
        # 3. Otherwise use cry classification
        
        is_respiratory_sound = pulm_label.lower() in respiratory_sounds
        pulm_is_confident = pulm_conf > 0.4  # Reasonable threshold
        pulm_beats_cry = pulm_conf > (cry_conf + 0.1)  # Pulmonary wins by margin
        
        use_pulmonary = (is_respiratory_sound and pulm_is_confident) or pulm_beats_cry
        
        if use_pulmonary:
            # Return pulmonary result as primary
            primary = pulmonary_result.copy()
            primary["audio_type"] = "respiratory"
            primary["alternative"] = cry_result
            primary["detection_reason"] = f"Respiratory sound detected ({pulm_label}: {pulm_conf*100:.1f}%)"
            print(f"[AUTO] Detected RESPIRATORY: {pulm_label} ({pulm_conf*100:.1f}%) vs cry {cry_result.get('label')} ({cry_conf*100:.1f}%)")
        else:
            # Return cry result as primary
            primary = cry_result.copy()
            primary["audio_type"] = "cry"
            primary["alternative"] = pulmonary_result
            primary["detection_reason"] = f"Baby cry detected ({cry_result.get('label')}: {cry_conf*100:.1f}%)"
            print(f"[AUTO] Detected CRY: {cry_result.get('label')} ({cry_conf*100:.1f}%) vs respiratory {pulm_label} ({pulm_conf*100:.1f}%)")
        
        primary["cry_result"] = cry_result
        primary["pulmonary_result"] = pulmonary_result
        
        return primary
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models"""
        info = {
            "total_backbones": 6,
            "loaded_backbones": 0,
            "models": {},
            "device": str(self.device)
        }
        
        for model_name, config in self.model_configs.items():
            is_loaded = self.models.get(model_name) is not None
            info["models"][model_name] = {
                "loaded": is_loaded,
                "description": config["description"],
                "cry_weight": config["cry_weight"],
                "pulmonary_weight": config["pulmonary_weight"]
            }
            if is_loaded:
                info["loaded_backbones"] += 1
        
        return info
    
    def save_classifiers(self, save_dir: str):
        """Save all trained classifier heads"""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for name, classifier in self.classifiers.items():
            torch.save(classifier.state_dict(), save_path / f"{name}.pt")
        
        print(f"Saved {len(self.classifiers)} classifier heads to {save_dir}")
    
    def load_classifiers(self, load_dir: str):
        """Load pre-trained classifier heads"""
        load_path = Path(load_dir)
        
        if not load_path.exists():
            print(f"No classifier directory found at {load_dir}")
            return
        
        loaded = 0
        for classifier_file in load_path.glob("*.pt"):
            name = classifier_file.stem
            if name in self.classifiers:
                self.classifiers[name].load_state_dict(
                    torch.load(classifier_file, map_location=self.device)
                )
                loaded += 1
        
        print(f"Loaded {loaded} classifier heads from {load_dir}")
    
    def set_training_mode(self, train: bool = True):
        """Set models to training or evaluation mode"""
        for classifier in self.classifiers.values():
            if train:
                classifier.train()
            else:
                classifier.eval()
        
        # Keep backbone models frozen
        for model_name, model in self.models.items():
            if model is not None and hasattr(model, 'eval'):
                model.eval()
    
    async def cleanup(self):
        """Clean up model resources"""
        self.models = {}
        self.processors = {}
        self.classifiers = {}
        self.is_initialized = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print("  Ensemble models cleaned up")
