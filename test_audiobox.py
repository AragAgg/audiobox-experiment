#!/usr/bin/env python3
"""
AudioBox Aesthetics quality scorer for audio files.

Scores audio files using AudioBox Aesthetics and applies configurable quality thresholds.

Usage:
    python test_audiobox.py /path/to/audio/directory
    python test_audiobox.py /path/to/audio/directory --output results.csv

Environment variables:
    AUDIOBOX_PC_THRESHOLD: Production quality threshold (default: 3.0)
    AUDIOBOX_CE_THRESHOLD: Content engagement threshold (default: 5.0)
    AUDIOBOX_PQ_CE_THRESHOLD: PQ-CE difference threshold (default: 2.0)
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Tuple, List
from dataclasses import dataclass

import torch
import soundfile as sf


@dataclass
class AudioResult:
    """Result for a single audio file."""
    filename: str
    ce: float
    cu: float
    pc: float
    pq: float
    passes: bool
    reason: str


class AudioBoxScorer:
    """AudioBox Aesthetics quality scorer."""
    
    def __init__(self, device: str = None):
        """Initialize AudioBox scorer."""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load thresholds from environment
        self.pc_threshold = float(os.environ.get('AUDIOBOX_PC_THRESHOLD', '3.0'))
        self.ce_threshold = float(os.environ.get('AUDIOBOX_CE_THRESHOLD', '5.0'))
        self.pq_ce_threshold = float(os.environ.get('AUDIOBOX_PQ_CE_THRESHOLD', '2.0'))
        
        print(f"Loading AudioBox Aesthetics model on {self.device}...")
        print(f"Thresholds: PC<{self.pc_threshold} OR CE>{self.ce_threshold}, PQ-CE<{self.pq_ce_threshold}")
        
        try:
            from audiobox_aesthetics.infer import initialize_predictor
            self.predictor = initialize_predictor()
            self._available = True
            print("AudioBox Aesthetics model loaded successfully")
        except Exception as e:
            print(f"ERROR: AudioBox Aesthetics not available: {e}")
            self._available = False
            self.predictor = None
    
    @property
    def available(self) -> bool:
        return self._available
    
    def get_scores(self, audio_path: str) -> Dict[str, float]:
        """Get AudioBox scores for an audio file."""
        if not self._available:
            return {'CE': 5.0, 'CU': 5.0, 'PC': 5.0, 'PQ': 5.0}
        
        try:
            batch = [{"path": audio_path}]
            
            with torch.no_grad():
                results = self.predictor.forward(batch)
            
            if results and len(results) > 0:
                result = results[0]
                return {
                    'CE': result.get('CE', 5.0),
                    'CU': result.get('CU', 5.0),
                    'PC': result.get('PC', 5.0),
                    'PQ': result.get('PQ', 5.0)
                }
            else:
                return {'CE': 5.0, 'CU': 5.0, 'PC': 5.0, 'PQ': 5.0}
                
        except Exception as e:
            print(f"  ERROR scoring {audio_path}: {e}")
            return {'CE': 0.0, 'CU': 0.0, 'PC': 10.0, 'PQ': 0.0}
    
    def passes_quality(self, scores: Dict[str, float]) -> Tuple[bool, str]:
        """
        Check if audio passes quality threshold.
        
        Returns:
            Tuple of (passes, reason_string)
        """
        ce = scores['CE']
        pc = scores['PC']
        pq = scores['PQ']
        
        # Quality criteria
        pc_ok = pc < self.pc_threshold or ce > self.ce_threshold
        pq_ce_ok = (pq - ce) < self.pq_ce_threshold
        
        passes = pc_ok and pq_ce_ok
        
        # Build reason string
        reasons = []
        if not pc_ok:
            reasons.append(f"PC={pc:.2f}>={self.pc_threshold} AND CE={ce:.2f}<={self.ce_threshold}")
        if not pq_ce_ok:
            reasons.append(f"PQ-CE={pq-ce:.2f}>={self.pq_ce_threshold}")
        
        reason = "; ".join(reasons) if reasons else "OK"
        
        return passes, reason
    
    def score_file(self, audio_path: str) -> AudioResult:
        """Score a single audio file."""
        scores = self.get_scores(audio_path)
        passes, reason = self.passes_quality(scores)
        
        return AudioResult(
            filename=Path(audio_path).name,
            ce=scores['CE'],
            cu=scores['CU'],
            pc=scores['PC'],
            pq=scores['PQ'],
            passes=passes,
            reason=reason
        )


def find_audio_files(directory: Path) -> List[Path]:
    """Find all audio files in directory."""
    extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.webm'}
    audio_files = []
    
    for f in directory.iterdir():
        if f.is_file() and f.suffix.lower() in extensions:
            audio_files.append(f)
    
    return sorted(audio_files)


def main():
    parser = argparse.ArgumentParser(
        description="Score audio files using AudioBox Aesthetics"
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing audio files to score"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file for results (optional)"
    )
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"ERROR: Directory not found: {input_dir}")
        sys.exit(1)
    
    # Find audio files
    audio_files = find_audio_files(input_dir)
    if not audio_files:
        print(f"No audio files found in {input_dir}")
        sys.exit(1)
    
    print(f"Found {len(audio_files)} audio files in {input_dir}")
    print("-" * 80)
    
    # Initialize scorer
    scorer = AudioBoxScorer()
    if not scorer.available:
        print("AudioBox not available. Exiting.")
        sys.exit(1)
    
    print("-" * 80)
    print(f"{'File':<40} {'CE':>6} {'CU':>6} {'PC':>6} {'PQ':>6} {'Pass':>6} Reason")
    print("-" * 80)
    
    results: List[AudioResult] = []
    passed = 0
    failed = 0
    
    for audio_path in audio_files:
        result = scorer.score_file(str(audio_path))
        results.append(result)
        
        if result.passes:
            passed += 1
            status = "✓"
        else:
            failed += 1
            status = "✗"
        
        # Truncate filename if too long
        name = result.filename
        if len(name) > 38:
            name = name[:35] + "..."
        
        print(f"{name:<40} {result.ce:>6.2f} {result.cu:>6.2f} {result.pc:>6.2f} {result.pq:>6.2f} {status:>6} {result.reason}")
    
    print("-" * 80)
    print(f"Summary: {passed} passed, {failed} failed out of {len(results)} files")
    print(f"Pass rate: {100*passed/len(results):.1f}%")
    
    # Save to CSV if requested
    if args.output:
        import csv
        with open(args.output, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['filename', 'CE', 'CU', 'PC', 'PQ', 'passes', 'reason'])
            for r in results:
                writer.writerow([r.filename, r.ce, r.cu, r.pc, r.pq, r.passes, r.reason])
        print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()

