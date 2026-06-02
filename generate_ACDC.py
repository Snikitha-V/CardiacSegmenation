#!/usr/bin/env python3
"""
ACDC Motion Dataset Generator
Injects realistic MRI artifacts into clean ACDC cine-MRI data.

Usage:
    python generate_motion_dataset.py --data_dir ./acdc --output_dir ./acdc_motion --n_variants 5
"""

import argparse
import json
import nibabel as nib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.ndimage import gaussian_filter, shift, rotate, map_coordinates
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm
import multiprocessing as mp
from dataclasses import dataclass, asdict
from typing import Tuple, List, Dict

@dataclass
class ArtifactConfig:
    """Artifact parameters"""
    noise_snr: float = 30.0
    motion_sigma: float = 0.0
    respiratory_amp: float = 0.0
    misalign_px: float = 0.0
    misalign_rot: float = 0.0
    bias_level: float = 1.0
    arrhythmia_jitter: float = 0.0
    ghost_intensity: float = 0.0
    ghost_offset: int = 0
    radial_undersample_factor: float = 1.0
    epi_factor: float = 0.0
    t2star_blur: float = 0.0

class ACDCMotionInjector:
    """Injects comprehensive motion artifacts into ACDC data"""
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        
    def corrupt_patient(self, image_4d: np.ndarray, params: ArtifactConfig) -> np.ndarray:
        """Apply artifact cascade to patient data"""
        corrupted = image_4d.copy().astype(np.float32)
        
        # 1. Bias field (hardware)
        if params.bias_level != 1.0:
            corrupted = self._apply_bias_field(corrupted, params.bias_level)
        
        # 2. Radial undersampling (k-space)
        if params.radial_undersample_factor > 1.0:
            corrupted = self._apply_radial_undersampling(corrupted, params.radial_undersample_factor)
        
        # 3. T2* blurring (susceptibility)
        if params.t2star_blur > 0:
            corrupted = self._apply_t2star_blurring(corrupted, params.t2star_blur)
        
        # 4. Cardiac + respiratory motion
        if params.motion_sigma > 0:
            corrupted = self._apply_motion_blur(corrupted, params.motion_sigma, params.respiratory_amp)
        
        # 5. Arrhythmia (temporal jitter)
        if params.arrhythmia_jitter > 0:
            corrupted = self._apply_arrhythmia(corrupted, params.arrhythmia_jitter)
        
        # 6. Slice misalignment
        if params.misalign_px > 0:
            corrupted = self._apply_misalignment(corrupted, params.misalign_px, params.misalign_rot)
        
        # 7. EPI distortion
        if params.epi_factor > 0:
            corrupted = self._apply_epi_distortion(corrupted, params.epi_factor)
        
        # 8. Rician noise (always last)
        if params.noise_snr < 30:
            corrupted = self._apply_rician_noise(corrupted, params.noise_snr)
        
        # 9. Ghosting
        if params.ghost_intensity > 0:
            corrupted = self._apply_ghosting(corrupted, params.ghost_intensity, params.ghost_offset)
        
        return corrupted
    
    def _apply_rician_noise(self, image: np.ndarray, snr_db: float) -> np.ndarray:
        signal_power = np.mean(image**2)
        snr_linear = 10**(snr_db / 10)
        noise_sigma = np.sqrt(signal_power / (2 * snr_linear))
        
        noise_real = self.rng.normal(0, noise_sigma, image.shape)
        noise_imag = self.rng.normal(0, noise_sigma, image.shape)
        
        return np.sqrt((image + noise_real)**2 + noise_imag**2)
    
    def _apply_motion_blur(self, image: np.ndarray, sigma: float, resp_amp: float) -> np.ndarray:
        blurred = gaussian_filter(image, sigma=(sigma, 0, 0, 0), mode='wrap')
        
        if resp_amp > 0:
            T = image.shape[0]
            breathing = resp_amp * np.sin(0.2 * np.linspace(0, 2*np.pi, T))
            for t in range(T):
                for slice_idx in range(blurred.shape[-1]):
                    blurred[t, ..., slice_idx] = shift(
                        blurred[t, ..., slice_idx],
                        shift=(breathing[t], 0),
                        mode='nearest'
                    )
        return blurred
    
    def _apply_misalignment(self, image: np.ndarray, px: float, rot: float) -> np.ndarray:
        T, H, W, S = image.shape
        corrupted = np.zeros_like(image)
        
        for slice_idx in range(S):
            drift_x = self.rng.uniform(-px, px) * (slice_idx / S)
            drift_rot = self.rng.uniform(-rot, rot) * (slice_idx / S)
            
            for t in range(T):
                time_var = 0.3 * np.sin(2 * np.pi * t / T)
                total_shift = drift_x + time_var * px * 0.5
                total_rot = drift_rot + time_var * rot * 0.5
                
                frame = image[t, ..., slice_idx]
                if px > 0:
                    frame = shift(frame, shift=(total_shift, total_shift*0.5), mode='nearest')
                if rot > 0:
                    frame = rotate(frame, angle=total_rot, reshape=False, mode='nearest')
                
                corrupted[t, ..., slice_idx] = frame
        
        return corrupted
    
    def _apply_bias_field(self, image: np.ndarray, level: float) -> np.ndarray:
        H, W = image.shape[-3:-1]
        y, x = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
        
        bias = level + 0.1*self.rng.randn() + 0.1*self.rng.randn()*x + 0.1*self.rng.randn()*y
        bias = gaussian_filter(bias, sigma=min(H, W)/12)
        bias = np.clip(bias, 0.5, 1.5)
        
        for t in range(image.shape[0]):
            for slice_idx in range(image.shape[-1]):
                image[t, ..., slice_idx] *= bias
        
        return image
    
    def _apply_arrhythmia(self, image: np.ndarray, jitter: float) -> np.ndarray:
        T = image.shape[0]
        t_orig = np.linspace(0, 1, T)
        jittered = np.sort(t_orig + jitter * self.rng.randn(T))
        
        corrupted = np.zeros_like(image)
        for slice_idx in range(image.shape[-1]):
            for y in range(image.shape[1]):
                for x in range(image.shape[2]):
                    interp = RegularGridInterpolator(
                        (t_orig,), image[:, y, x, slice_idx],
                        bounds_error=False, fill_value='extrapolate'
                    )
                    corrupted[:, y, x, slice_idx] = interp(jittered)
        
        return corrupted
    
    def _apply_ghosting(self, image: np.ndarray, intensity: float, offset: int) -> np.ndarray:
        corrupted = image.copy()
        for t in range(image.shape[0]):
            ghost = np.roll(image[t], shift=offset, axis=0)
            corrupted[t] = image[t] + intensity * ghost
        return np.clip(corrupted, 0, 1)
    
    def _apply_radial_undersampling(self, image: np.ndarray, factor: float) -> np.ndarray:
        if factor <= 1.0:
            return image
        
        corrupted = np.zeros_like(image)
        # Cap number of angles to avoid pathological slowdowns
        max_angles = 64
        num_angles = max(8, min(max_angles, int(180 / factor)))
        for t in range(image.shape[0]):
            for slice_idx in range(image.shape[-1]):
                frame = image[t, ..., slice_idx]
                kspace = np.fft.fftshift(np.fft.fft2(frame))
                
                H, W = frame.shape
                cy, cx = H // 2, W // 2
                mask = np.zeros((H, W), dtype=bool)
                
                angles = np.linspace(0, 2*np.pi, num_angles, endpoint=False)
                for angle in angles:
                    x = np.arange(-cx, cx)
                    # use a numerically-stable parametric ray sampling
                    y = np.tan(angle) * x
                    coords = np.column_stack([
                        np.clip(cy + y, 0, H-1),
                        np.clip(cx + x, 0, W-1)
                    ]).astype(int)
                    for coord in np.unique(coords, axis=0):
                        mask[coord[0], coord[1]] = True
                
                center_radius = min(H, W) // 8
                y, x = np.ogrid[:H, :W]
                mask = mask | ((x - cx)**2 + (y - cy)**2 <= center_radius**2)
                
                kspace_undersampled = kspace * mask
                reconstructed = np.fft.ifft2(np.fft.ifftshift(kspace_undersampled))
                corrupted[t, ..., slice_idx] = np.abs(reconstructed)
        
        return corrupted
    
    def _apply_epi_distortion(self, image: np.ndarray, factor: float) -> np.ndarray:
        T, H, W, S = image.shape
        y, x = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
        distortion_map = np.sin(3 * np.pi * x) * np.exp(-y**2)
        
        corrupted = np.zeros_like(image)
        for t in range(T):
            for slice_idx in range(S):
                frame = image[t, ..., slice_idx]
                coords = np.array([y + factor * distortion_map, x])
                corrupted[t, ..., slice_idx] = map_coordinates(frame, coords, order=1, mode='nearest')
        
        return corrupted
    
    def _apply_t2star_blurring(self, image: np.ndarray, sigma: float) -> np.ndarray:
        H, W = image.shape[-3:-1]
        y, x = np.meshgrid(np.linspace(-1, 1, H), np.linspace(-1, 1, W), indexing='ij')
        susc_map = np.exp(-(x**2 + y**2) / 0.5)
        
        for t in range(image.shape[0]):
            for slice_idx in range(image.shape[-1]):
                image[t, ..., slice_idx] = gaussian_filter(
                    image[t, ..., slice_idx],
                    sigma=sigma * susc_map
                )
        return image

def detect_time_axis(arr: np.ndarray, max_time: int = 60) -> int:
    """Heuristic to detect the time axis in an array.

    Prefer short axes (<= max_time) as time candidates, and among candidates
    pick the axis with highest normalized variance. Fall back to global best
    if no short axis exists.
    """
    ndim = arr.ndim
    axes = list(range(ndim))

    def score_for_axis(axis: int) -> float:
        try:
            v = arr.mean(axis=tuple(i for i in range(ndim) if i != axis))
            return float(np.var(v) / (np.mean(v) + 1e-8))
        except Exception:
            return 0.0

    # Prefer short axes (typical T <= max_time)
    candidates = [a for a in axes if arr.shape[a] <= max_time]
    if candidates:
        scores = [score_for_axis(a) for a in candidates]
        return int(candidates[int(np.argmax(scores))])

    # Fallback: choose axis with highest score
    scores = [score_for_axis(a) for a in axes]
    return int(np.argmax(scores))


def normalize_to_thws(arr: np.ndarray) -> np.ndarray:
    """Normalize an array of shape (various) to (T, H, W, S).

    Works for 2D, 3D and 4D inputs by detecting the time axis and
    arranging spatial axes in (H, W) order; a final slice axis S is
    added if missing.
    """
    arr = np.asarray(arr)
    if arr.ndim == 2:
        H, W = arr.shape
        return arr[np.newaxis, :, :, np.newaxis].astype(np.float32)

    if arr.ndim == 3:
        # Decide whether 3D arr is (T, H, W) or (H, W, S).
        # If the first axis is small (<= max_time) and the others are larger,
        # treat it as temporal; otherwise treat as spatial (H,W,S).
        max_time = 60
        if arr.shape[0] <= max_time and arr.shape[1] > max_time and arr.shape[2] > max_time:
            # (T, H, W)
            t_axis = 0
            axes = [1, 2]
            new_axes = [t_axis] + axes
            out = np.transpose(arr, tuple(new_axes))
            return out[..., np.newaxis].astype(np.float32)
        else:
            # Assume (H, W, S) -> expand to (1, H, W, S)
            return arr[np.newaxis, :, :, :].astype(np.float32)

    if arr.ndim == 4:
        t_axis = detect_time_axis(arr)
        axes = [i for i in range(4) if i != t_axis]
        # Preserve the original order for spatial axes; pick first two as H,W
        spatial_axes = axes[:2]
        rem_axes = [a for a in axes if a not in spatial_axes]
        slice_axis = rem_axes[0] if rem_axes else None
        new_axes = [t_axis] + spatial_axes + ([slice_axis] if slice_axis is not None else [])
        out = np.transpose(arr, tuple(new_axes))
        if out.ndim == 3:
            out = out[..., np.newaxis]
        return out.astype(np.float32)

    # Fallback: return as float32 and add singleton axes
    return arr.astype(np.float32)[np.newaxis, ..., np.newaxis]


def load_acdc_patient(patient_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Load ACDC patient data and normalize to (T, H, W, S)."""
    patient_id = patient_dir.name
    img_path = patient_dir / f"{patient_id}_4d.nii.gz"
    lab_path = patient_dir / f"{patient_id}_gt.nii.gz"
    
    if not img_path.exists():
        raise FileNotFoundError(f"Missing image file for {patient_id}: {img_path}")

    img_nii = nib.load(img_path)
    image_raw = img_nii.get_fdata()
    image = normalize_to_thws(image_raw)

    # Load label(s)
    if lab_path.exists():
        lab_nii = nib.load(lab_path)
        label_raw = lab_nii.get_fdata()
        label = normalize_to_thws(label_raw)
    else:
        # Look for per-frame labels like patient001_frame01_gt.nii.gz
        frame_gt_files = sorted(patient_dir.glob(f"{patient_id}_frame*_gt.nii.gz"))
        if frame_gt_files:
            frames = []
            for f in frame_gt_files:
                try:
                    nii = nib.load(f)
                    frames.append(nii.get_fdata())
                except Exception:
                    continue
            if len(frames) > 0:
                stacked = np.stack(frames, axis=0)
                label = normalize_to_thws(stacked)
            else:
                # Fallback: zeros matching image spatial dims
                T, H, W, S = image.shape
                label = np.zeros((T, H, W, S), dtype=np.uint8)
        else:
            # No GT available; create zero labels matching image shape
            T, H, W, S = image.shape
            label = np.zeros((T, H, W, S), dtype=np.uint8)

    # Ensure label has same T and spatial dims as image
    label = np.asarray(label)
    if label.ndim == 3:
        label = label[..., np.newaxis]
    if label.shape[1:] != image.shape[1:]:
        # Try to reshape/transpose label into (T,H,W,S) conservatively
        label = normalize_to_thws(label)

    # If time lengths differ (e.g., single static GT), replicate across time
    if label.shape[0] != image.shape[0]:
        T = image.shape[0]
        label = np.repeat(label, T, axis=0)
        label = label[:T]

    # Final dtypes and normalization
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    label = label.astype(np.uint8)

    return image, label, img_nii.affine, patient_id

def generate_artifact_params(severity: str = "random") -> ArtifactConfig:
    """Generate artifact parameters"""
    if severity == "random":
        return ArtifactConfig(
            noise_snr=np.random.choice([30, 25, 20, 15, 10]),
            motion_sigma=np.random.uniform(0, 3),
            misalign_px=np.random.uniform(0, 10),
            bias_level=np.random.uniform(0.7, 1.0),
            radial_undersample_factor=np.random.choice([1, 2, 3, 4]),
            epi_factor=np.random.uniform(0, 0.2),
            t2star_blur=np.random.uniform(0, 3)
        )
    elif severity == "mild":
        return ArtifactConfig(noise_snr=25, motion_sigma=1, misalign_px=3, bias_level=0.9)
    elif severity == "severe":
        return ArtifactConfig(noise_snr=15, motion_sigma=3, misalign_px=10, bias_level=0.7)
    else:
        return ArtifactConfig()

def process_patient(args: Tuple[Path, Path, int, str]) -> List[Dict]:
    """Process a single patient (for multiprocessing)"""
    patient_dir, output_dir, n_variants, severity = args
    
    try:
        # Load patient
        image, label, affine, patient_id = load_acdc_patient(patient_dir)
        
        injector = ACDCMotionInjector(seed=hash(patient_id) % 2**32)
        metadata = []
        
        # Save clean variant
        clean_dir = output_dir / "clean" / patient_id
        clean_dir.mkdir(parents=True, exist_ok=True)
        
        nib.save(
            nib.Nifti1Image(image, affine),
            clean_dir / f"{patient_id}_clean.nii.gz"
        )
        nib.save(
            nib.Nifti1Image(label, affine),
            clean_dir / f"{patient_id}_clean_gt.nii.gz"
        )
        
        metadata.append({
            'patient_id': patient_id,
            'variant_id': f"{patient_id}_clean",
            'artifact_type': 'clean',
            'severity': 0,
            'file_path': str(clean_dir / f"{patient_id}_clean.nii.gz"),
            'gt_path': str(clean_dir / f"{patient_id}_clean_gt.nii.gz")
        })
        
        # Generate corrupted variants
        for variant_idx in range(n_variants):
            params = generate_artifact_params(severity)
            corrupted = injector.corrupt_patient(image, params)
            
            # Save
            variant_id = f"{patient_id}_variant_{variant_idx:03d}"
            corrupted_dir = output_dir / "corrupted" / patient_id
            corrupted_dir.mkdir(parents=True, exist_ok=True)
            
            nib.save(
                nib.Nifti1Image(corrupted, affine),
                corrupted_dir / f"{variant_id}.nii.gz"
            )
            nib.save(
                nib.Nifti1Image(label, affine),
                corrupted_dir / f"{variant_id}_gt.nii.gz"
            )
            
            # Save parameters
            with open(corrupted_dir / f"{variant_id}_params.json", "w") as f:
                json.dump(asdict(params), f, indent=2)
            
            # Compute severity score
            severity_score = sum([
                (30 - params.noise_snr) / 30,
                min(params.motion_sigma / 5.0, 1.0),
                min(params.misalign_px / 15.0, 1.0),
                (1.0 - params.bias_level),
                min(params.radial_undersample_factor - 1.0, 1.0),
                params.epi_factor,
                min(params.t2star_blur / 4.0, 1.0)
            ]) / 7.0
            
            metadata.append({
                'patient_id': patient_id,
                'variant_id': variant_id,
                'artifact_type': 'mixed',
                'severity': severity_score,
                'file_path': str(corrupted_dir / f"{variant_id}.nii.gz"),
                'gt_path': str(corrupted_dir / f"{variant_id}_gt.nii.gz"),
                **asdict(params)
            })
        
        return metadata
        
    except Exception as e:
        print(f"Error processing {patient_dir.name}: {e}")
        return []

def main():
    parser = argparse.ArgumentParser(description="Generate ACDC Motion Dataset")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to clean ACDC dataset")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--n_variants", type=int, default=5, help="Number of artifact variants per patient")
    parser.add_argument("--severity", type=str, choices=["random", "mild", "severe"], default="random")
    parser.add_argument("--n_workers", type=int, default=4, help="Number of parallel workers")
    args = parser.parse_args()
    
    # Setup
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Discover patients
    patient_dirs = [d for d in args.data_dir.iterdir() if d.is_dir() and d.name.startswith('patient')]
    if not patient_dirs:
        raise ValueError(f"No patient directories found in {args.data_dir}")
    
    print(f"Found {len(patient_dirs)} patients")
    print(f"Generating {args.n_variants} variants per patient...")
    print(f"Severity mode: {args.severity}")
    
    # Process patients in parallel
    pool_args = [(pd, args.output_dir, args.n_variants, args.severity) for pd in patient_dirs]
    
    all_metadata = []
    with mp.Pool(args.n_workers) as pool:
        for metadata_batch in tqdm(
            pool.imap_unordered(process_patient, pool_args),
            total=len(patient_dirs),
            desc="Processing patients"
        ):
            all_metadata.extend(metadata_batch)
    
    # Save metadata
    metadata_df = pd.DataFrame(all_metadata)
    metadata_df.to_csv(args.output_dir / "motion_dataset_metadata.csv", index=False)
    
    # Print summary
    total_variants = len(metadata_df)
    print(f"\nDataset generation complete!")
    print(f"Total variants: {total_variants}")
    print(f"Clean cases: {len(metadata_df[metadata_df['artifact_type'] == 'clean'])}")
    print(f"Corrupted cases: {len(metadata_df[metadata_df['artifact_type'] == 'mixed'])}")
    print(f"Mean severity: {metadata_df['severity'].mean():.3f}")
    print(f"Metadata saved to: {args.output_dir / 'motion_dataset_metadata.csv'}")
    
    # Verify integrity
    print("\nVerifying dataset integrity...")
    failed_loads = 0
    for idx, row in tqdm(metadata_df.iterrows(), total=len(metadata_df), desc="Verifying"):
        try:
            img = nib.load(row['file_path']).get_fdata()
            lab = nib.load(row['gt_path']).get_fdata()
            if img.shape != lab.shape:
                failed_loads += 1
        except:
            failed_loads += 1
    
    print(f"Verification complete. Failed loads: {failed_loads}")

if __name__ == "__main__":
    main()