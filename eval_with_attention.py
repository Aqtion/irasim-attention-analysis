#!/usr/bin/env python3
"""
IRASim Evaluation with Attention Analysis

This script runs evaluation and captures attention patterns for analysis.
Usage: python eval_with_attention.py --config configs/evaluation/bridge/vdm.yaml --ckpt path/to/checkpoint.pt
"""

import argparse
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
import yaml
from omegaconf import OmegaConf
import os
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.irasim import IRASim_models
from attention_analysis_simple import analyze_irasim_attention, print_attention_summary


def load_model_and_config(config_path, checkpoint_path=None):
    """Load IRASim model and config (IRASim-style)"""
    
    # Load config
    if config_path.endswith('.yaml'):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        config = OmegaConf.create(config)
    else:
        config = OmegaConf.load(config_path)
    
    print(f"Config loaded from: {config_path}")
    
    # Get checkpoint path from config if not provided
    if checkpoint_path is None:
        if hasattr(config, 'evaluate_checkpoint') and config.evaluate_checkpoint:
            checkpoint_path = config.evaluate_checkpoint
            print(f"Using checkpoint from config: {checkpoint_path}")
        else:
            raise ValueError("No checkpoint specified and no 'evaluate_checkpoint' in config")
    
    # Get model name from config
    model_name = config.model.replace('-', '_').replace('/', '_')  # IRASim-XL/2 -> IRASim_XL_2
    
    print(f"Model type: {model_name}")
    
    # Initialize model with IRASim-style config
    model_kwargs = {
        'num_frames': config.num_frames,
        'learn_sigma': getattr(config, 'learn_sigma', True),
        'extras': config.extras,
    }
    
    # Add video size if available
    if hasattr(config, 'video_size'):
        model_kwargs['input_size'] = config.video_size[0]  # Assuming square for now
    
    # Add attention mode
    if hasattr(config, 'attention_mode'):
        model_kwargs['attention_mode'] = config.attention_mode
    
    print(f"Model kwargs: {model_kwargs}")
    
    # Initialize model
    model = IRASim_models[model_name](**model_kwargs)
    
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    
    # Handle relative paths
    if not os.path.isabs(checkpoint_path):
        # Look for checkpoint relative to config directory or current directory
        config_dir = os.path.dirname(config_path)
        possible_paths = [
            checkpoint_path,
            os.path.join(config_dir, checkpoint_path),
            os.path.join(os.getcwd(), checkpoint_path),
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                checkpoint_path = path
                break
        else:
            print(f"❌ Checkpoint not found in any of these locations:")
            for path in possible_paths:
                print(f"  - {path}")
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        print("✅ Model loaded successfully!")
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        raise
    
    return model, config


def create_sample_data(config, device='cpu'):
    """Create sample data for attention analysis (IRASim-style)"""
    
    batch_size = 1
    num_frames = config.num_frames
    video_size = getattr(config, 'video_size', [256, 256])
    
    # Handle video size format
    if isinstance(video_size, list) and len(video_size) == 2:
        height, width = video_size
    else:
        height = width = video_size if isinstance(video_size, int) else 256
    
    # Video input - IRASim typically uses 4 channels (RGB + something else?)
    in_channels = 4  # Standard for IRASim
    video = torch.randn(batch_size, num_frames, in_channels, height, width).to(device)
    
    # Diffusion timestep
    timestep = torch.randint(100, 900, (batch_size,)).to(device)  # Mid-range timestep
    
    # Actions based on dataset from config
    dataset = getattr(config, 'dataset', 'rt1')
    
    if dataset == 'languagetable':
        # LanguageTable: 2D coordinates  
        actions = torch.randn(batch_size, num_frames, 2).to(device)
    elif dataset in ['rt1', 'bridge']:
        # RT1/Bridge: 7D action space (position + orientation + gripper)
        actions = torch.randn(batch_size, num_frames, 7).to(device)
    else:
        # Default action space
        actions = torch.randn(batch_size, num_frames, 7).to(device)
    
    print(f"Dataset: {dataset}")
    print(f"Video size: {height}x{width}")
    print(f"Channels: {in_channels}")
    
    return video, timestep, actions


def enable_attention_capture(model):
    """Enable attention capture for all Attention modules"""
    capture_count = 0
    for name, module in model.named_modules():
        if hasattr(module, 'capture_attention'):
            module.capture_attention = True
            capture_count += 1
            print(f"  ✓ Enabled capture for: {name}")
    
    print(f"Enabled attention capture for {capture_count} modules")
    return capture_count > 0


def disable_attention_capture(model):
    """Disable attention capture and clear stored data"""
    for name, module in model.named_modules():
        if hasattr(module, 'capture_attention'):
            module.capture_attention = False
            module.last_attention_weights = None
            if hasattr(module, 'last_input_tokens'):
                module.last_input_tokens = None
            if hasattr(module, 'last_qkv'):
                module.last_qkv = None


def extract_raw_attention_data(model):
    """Extract raw attention data from model for manual analysis"""
    attention_data = {}
    
    for name, module in model.named_modules():
        if hasattr(module, 'last_attention_weights') and module.last_attention_weights is not None:
            attention_data[name] = {
                'attention_weights': module.last_attention_weights.detach().cpu(),
                'input_tokens': getattr(module, 'last_input_tokens', None),
                'qkv': getattr(module, 'last_qkv', None),
                'layer_name': name
            }
    
    return attention_data


def main():
    parser = argparse.ArgumentParser(description='IRASim Evaluation with Attention Analysis')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--ckpt', type=str, default=None, help='Path to checkpoint file (optional, uses config if not specified)')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto/cpu/cuda)')
    parser.add_argument('--save-attention', action='store_true', help='Save raw attention data to file')
    parser.add_argument('--output-dir', type=str, default='./attention_outputs', help='Output directory')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Load model and config (checkpoint from config if not specified)
        model, config = load_model_and_config(args.config, args.ckpt)
        model.to(device)
        
        # Create sample data
        print("\\nCreating sample data...")
        video, timestep, actions = create_sample_data(config, device)
        
        print(f"Video shape: {video.shape}")
        print(f"Timestep: {timestep}")
        print(f"Actions shape: {actions.shape}")
        print(f"Dataset: {getattr(config.model.params, 'dataset', 'unknown')}")
        print(f"Model extras: {getattr(config.model.params, 'extras', 'unknown')}")
        
        # Enable attention capture
        print("\\nEnabling attention capture...")
        capture_enabled = enable_attention_capture(model)
        
        if not capture_enabled:
            print("❌ No attention modules found with capture capability!")
            print("Make sure your IRASim model has the modified Attention class.")
            return
        
        # Run forward pass to capture attention
        print("\\nRunning forward pass...")
        with torch.no_grad():
            output = model(video, timestep, actions=actions)
        
        print(f"Model output shape: {output.shape}")
        
        # Method 1: Use the comprehensive analysis tool
        print("\\n" + "="*60)
        print("COMPREHENSIVE ATTENTION ANALYSIS")
        print("="*60)
        
        # Re-run with our analysis tool (it will re-enable capture internally)
        disable_attention_capture(model)  # Clean slate first
        results = analyze_irasim_attention(model, video, timestep, actions)
        
        if results:
            print_attention_summary(results)
            
            # Save analysis results
            if args.save_attention:
                analysis_file = os.path.join(args.output_dir, 'attention_analysis.pt')
                torch.save(results, analysis_file)
                print(f"\\n💾 Saved comprehensive analysis to: {analysis_file}")
        else:
            print("❌ No attention data captured in comprehensive analysis")
        
        # Method 2: Extract raw attention data for custom analysis
        print("\\n" + "="*60)
        print("RAW ATTENTION DATA EXTRACTION")
        print("="*60)
        
        # Re-enable capture for raw extraction
        enable_attention_capture(model)
        with torch.no_grad():
            _ = model(video, timestep, actions=actions)
        
        raw_attention_data = extract_raw_attention_data(model)
        
        if raw_attention_data:
            print(f"\\nExtracted raw attention from {len(raw_attention_data)} layers:")
            
            for layer_name, data in raw_attention_data.items():
                attn_shape = data['attention_weights'].shape
                print(f"  {layer_name}: {attn_shape}")
                
                # Quick analysis
                attn_weights = data['attention_weights']
                avg_attn = attn_weights.mean()
                max_attn = attn_weights.max()
                min_attn = attn_weights.min()
                
                print(f"    Mean: {avg_attn:.4f}, Max: {max_attn:.4f}, Min: {min_attn:.4f}")
            
            # Save raw data
            if args.save_attention:
                raw_file = os.path.join(args.output_dir, 'raw_attention_data.pt')
                torch.save(raw_attention_data, raw_file)
                print(f"\\n💾 Saved raw attention data to: {raw_file}")
                
                # Also save metadata
                metadata = {
                    'video_shape': video.shape,
                    'timestep': timestep.cpu(),
                    'actions_shape': actions.shape,
                    'config': OmegaConf.to_yaml(config),
                    'model_extras': getattr(config.model.params, 'extras', None),
                    'dataset': getattr(config.model.params, 'dataset', None)
                }
                metadata_file = os.path.join(args.output_dir, 'attention_metadata.pt')
                torch.save(metadata, metadata_file)
                print(f"💾 Saved metadata to: {metadata_file}")
        
        else:
            print("❌ No raw attention data extracted")
        
        # Clean up
        disable_attention_capture(model)
        
        print(f"\\n🎉 Attention analysis completed!")
        print(f"Results saved in: {args.output_dir}")
        
        print(f"\\n📖 How to use the saved data:")
        print(f"  # Load comprehensive analysis")
        print(f"  results = torch.load('{args.output_dir}/attention_analysis.pt')")
        print(f"  ")
        print(f"  # Load raw attention data")
        print(f"  raw_data = torch.load('{args.output_dir}/raw_attention_data.pt')")
        print(f"  layer_attention = raw_data['blocks.0.spatial_attn']['attention_weights']")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)