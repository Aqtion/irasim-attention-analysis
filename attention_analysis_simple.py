"""
Simple IRASim Attention Analysis

This module provides functions to analyze attention patterns in IRASim models by extracting
attention weights between frame tokens and understanding how action/timestep embeddings
influence the attention through AdaLN conditioning.

Usage:
    from attention_analysis_simple import analyze_irasim_attention
    
    results = analyze_irasim_attention(model, video, timestep, actions)
    print(f"Found attention in {len(results)} layers")
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class AttentionData:
    """Simple container for attention analysis results"""
    layer_name: str
    attention_weights: torch.Tensor  # [batch, heads, seq_len, seq_len]
    input_tokens: torch.Tensor       # [batch, seq_len, hidden_dim] 
    qkv_data: Optional[Dict[str, torch.Tensor]]  # Q, K, V tensors
    is_spatial: bool                 # True if spatial attention, False if temporal
    conditioning: Optional[torch.Tensor]  # AdaLN conditioning (timestep + action)


def enable_attention_capture(model):
    """Enable attention capture for all Attention modules in the model"""
    for name, module in model.named_modules():
        if hasattr(module, 'capture_attention'):
            module.capture_attention = True
    print(f"Enabled attention capture for model")


def disable_attention_capture(model):
    """Disable attention capture for all Attention modules in the model"""
    for name, module in model.named_modules():
        if hasattr(module, 'capture_attention'):
            module.capture_attention = False
            module.last_attention_weights = None
            module.last_input_tokens = None
            module.last_qkv = None
    print(f"Disabled attention capture for model")


def extract_attention_data(model) -> List[AttentionData]:
    """Extract attention data from all attention modules"""
    attention_results = []
    
    for name, module in model.named_modules():
        if hasattr(module, 'last_attention_weights') and module.last_attention_weights is not None:
            # Determine if this is spatial or temporal attention based on layer name and sequence length
            is_spatial = 'spatial' in name.lower() or (
                module.last_input_tokens is not None and 
                module.last_input_tokens.shape[1] == model.x_embedder.num_patches
            )
            
            attention_data = AttentionData(
                layer_name=name,
                attention_weights=module.last_attention_weights,
                input_tokens=module.last_input_tokens,
                qkv_data=module.last_qkv,
                is_spatial=is_spatial,
                conditioning=None  # Will be filled in analysis
            )
            
            attention_results.append(attention_data)
    
    return attention_results


def analyze_token_interactions(attention_data: AttentionData) -> Dict:
    """
    Analyze how different tokens interact in the attention
    
    For spatial attention: analyze how different patches attend to each other
    For temporal attention: analyze how different frames attend to each other
    """
    attn = attention_data.attention_weights  # [batch, heads, seq_len, seq_len]
    
    # Average across batch and heads for analysis
    avg_attn = attn.mean(dim=[0, 1])  # [seq_len, seq_len]
    
    analysis = {
        'layer_name': attention_data.layer_name,
        'attention_type': 'spatial' if attention_data.is_spatial else 'temporal',
        'sequence_length': avg_attn.shape[0],
        'mean_attention': avg_attn.mean().item(),
        'max_attention': avg_attn.max().item(),
        'min_attention': avg_attn.min().item(),
        'attention_entropy': compute_attention_entropy(avg_attn),
        'self_attention_strength': torch.diag(avg_attn).mean().item(),
        'cross_attention_strength': (avg_attn.sum() - torch.diag(avg_attn).sum()) / (avg_attn.numel() - avg_attn.shape[0])
    }
    
    if attention_data.is_spatial:
        # For spatial attention, analyze patch interaction patterns
        analysis.update(analyze_spatial_patterns(avg_attn))
    else:
        # For temporal attention, analyze frame interaction patterns  
        analysis.update(analyze_temporal_patterns(avg_attn))
    
    return analysis


def compute_attention_entropy(attention_matrix: torch.Tensor) -> float:
    """Compute average entropy of attention distributions"""
    # Add small epsilon to avoid log(0)
    attention_probs = torch.softmax(attention_matrix, dim=-1)
    entropy = -(attention_probs * torch.log(attention_probs + 1e-8)).sum(dim=-1)
    return entropy.mean().item()


def analyze_spatial_patterns(attention_matrix: torch.Tensor) -> Dict:
    """Analyze spatial attention patterns between patches"""
    seq_len = attention_matrix.shape[0]
    
    # Assume square spatial layout for patches
    spatial_size = int(np.sqrt(seq_len))
    if spatial_size * spatial_size != seq_len:
        # Not a perfect square, use approximation
        spatial_size = int(np.sqrt(seq_len))
    
    patterns = {
        'spatial_locality': compute_spatial_locality(attention_matrix, spatial_size),
        'attention_spread': compute_attention_spread(attention_matrix),
        'dominant_patches': get_dominant_patches(attention_matrix, top_k=5)
    }
    
    return patterns


def analyze_temporal_patterns(attention_matrix: torch.Tensor) -> Dict:
    """Analyze temporal attention patterns between frames"""
    seq_len = attention_matrix.shape[0]
    
    patterns = {
        'temporal_locality': compute_temporal_locality(attention_matrix),
        'future_vs_past_bias': compute_temporal_bias(attention_matrix),
        'frame_importance': get_frame_importance(attention_matrix)
    }
    
    return patterns


def compute_spatial_locality(attention_matrix: torch.Tensor, spatial_size: int) -> float:
    """Compute how much attention is focused on nearby patches"""
    seq_len = attention_matrix.shape[0]
    total_attention = 0.0
    local_attention = 0.0
    
    for i in range(seq_len):
        for j in range(seq_len):
            attn_weight = attention_matrix[i, j].item()
            total_attention += attn_weight
            
            # Convert linear indices to 2D coordinates
            i_y, i_x = divmod(i, spatial_size)
            j_y, j_x = divmod(j, spatial_size)
            
            # Consider patches within distance 1 as "local"
            distance = abs(i_y - j_y) + abs(i_x - j_x)  # Manhattan distance
            if distance <= 1:
                local_attention += attn_weight
    
    return local_attention / total_attention if total_attention > 0 else 0.0


def compute_attention_spread(attention_matrix: torch.Tensor) -> float:
    """Compute how spread out attention is (higher = more spread out)"""
    # Use variance of attention weights as a measure of spread
    attention_variance = attention_matrix.var(dim=-1).mean().item()
    return attention_variance


def get_dominant_patches(attention_matrix: torch.Tensor, top_k: int = 5) -> List[Tuple[int, float]]:
    """Get the most attended-to patches"""
    # Sum attention received by each patch
    attention_received = attention_matrix.sum(dim=0)
    
    # Get top-k patches
    top_values, top_indices = torch.topk(attention_received, min(top_k, len(attention_received)))
    
    return [(idx.item(), val.item()) for idx, val in zip(top_indices, top_values)]


def compute_temporal_locality(attention_matrix: torch.Tensor) -> float:
    """Compute how much attention is focused on nearby frames"""
    seq_len = attention_matrix.shape[0]
    total_attention = 0.0
    local_attention = 0.0
    
    for i in range(seq_len):
        for j in range(seq_len):
            attn_weight = attention_matrix[i, j].item()
            total_attention += attn_weight
            
            # Consider frames within distance 1 as "local"
            if abs(i - j) <= 1:
                local_attention += attn_weight
    
    return local_attention / total_attention if total_attention > 0 else 0.0


def compute_temporal_bias(attention_matrix: torch.Tensor) -> float:
    """Compute bias toward future vs past frames (positive = future bias)"""
    seq_len = attention_matrix.shape[0]
    future_attention = 0.0
    past_attention = 0.0
    
    for i in range(seq_len):
        for j in range(seq_len):
            attn_weight = attention_matrix[i, j].item()
            
            if j > i:  # Future frame
                future_attention += attn_weight
            elif j < i:  # Past frame
                past_attention += attn_weight
    
    total_directional = future_attention + past_attention
    if total_directional > 0:
        return (future_attention - past_attention) / total_directional
    return 0.0


def get_frame_importance(attention_matrix: torch.Tensor) -> List[float]:
    """Get importance score for each frame (how much attention it receives)"""
    attention_received = attention_matrix.sum(dim=0)
    return attention_received.tolist()


def extract_conditioning_info(model, timestep, actions, batches, frames) -> Dict:
    """Extract information about how timestep and action embeddings condition the model"""
    conditioning_info = {}
    
    # Get timestep embeddings
    with torch.no_grad():
        timestep_emb = model.t_embedder(timestep)
        conditioning_info['timestep_embedding'] = timestep_emb
        conditioning_info['timestep_norm'] = torch.norm(timestep_emb, dim=-1).mean().item()
    
    # Get action embeddings if available
    if actions is not None and hasattr(model, 'embed_state'):
        with torch.no_grad():
            if model.extras == 3:  # Frame-level
                if hasattr(model, 'embed_arm_state'):
                    # LanguageTable
                    arm_emb = model.embed_arm_state(actions)
                    action_emb = model.embed_state(arm_emb)
                else:
                    # RT1/Bridge
                    action_emb = model.embed_state(actions)
                conditioning_info['action_embedding'] = action_emb
                conditioning_info['action_norm'] = torch.norm(action_emb, dim=-1).mean().item()
                
            elif model.extras == 5:  # Video-level
                if hasattr(model, 'embed_arm_state'):
                    # LanguageTable with MLP
                    arm_emb = model.embed_arm_state(actions)
                    intermediate_emb = model.embed_state(arm_emb)
                    action_emb = model.mlp(intermediate_emb.reshape(batches, -1))
                else:
                    # RT1/Bridge flattened
                    actions_flat = actions.reshape(batches, -1)
                    action_emb = model.embed_state(actions_flat)
                conditioning_info['action_embedding'] = action_emb
                conditioning_info['action_norm'] = torch.norm(action_emb, dim=-1).mean().item()
    
    return conditioning_info


def analyze_irasim_attention(model, video, timestep, actions=None, **kwargs) -> Dict:
    """
    Main function to analyze attention patterns in IRASim
    
    Args:
        model: IRASim model
        video: Video tensor [batch, frames, channels, height, width]
        timestep: Timestep tensor [batch]  
        actions: Action tensor [batch, seq_len, action_dim] (optional)
        
    Returns:
        Dictionary containing attention analysis results
    """
    
    # Enable attention capture
    enable_attention_capture(model)
    
    try:
        # Forward pass to capture attention
        model.eval()
        with torch.no_grad():
            _ = model(video, timestep, actions=actions, **kwargs)
        
        # Extract attention data
        attention_data_list = extract_attention_data(model)
        
        if not attention_data_list:
            print("No attention data captured. Make sure model uses attention_mode='math'")
            return {}
        
        # Analyze each attention layer
        analysis_results = {}
        for attention_data in attention_data_list:
            layer_analysis = analyze_token_interactions(attention_data)
            analysis_results[attention_data.layer_name] = layer_analysis
        
        # Extract conditioning information
        batches, frames = video.shape[0], video.shape[1]
        conditioning_info = extract_conditioning_info(model, timestep, actions, batches, frames)
        
        # Compile final results
        results = {
            'layer_analyses': analysis_results,
            'conditioning_info': conditioning_info,
            'model_info': {
                'extras': getattr(model, 'extras', None),
                'dataset': getattr(getattr(model, 'args', None), 'dataset', 'unknown'),
                'num_attention_layers': len(attention_data_list),
                'video_shape': list(video.shape),
                'has_actions': actions is not None
            },
            'summary': generate_attention_summary(analysis_results)
        }
        
        return results
        
    finally:
        # Clean up
        disable_attention_capture(model)


def generate_attention_summary(analysis_results: Dict) -> Dict:
    """Generate a high-level summary of attention patterns"""
    
    if not analysis_results:
        return {}
    
    spatial_layers = [result for result in analysis_results.values() 
                     if result['attention_type'] == 'spatial']
    temporal_layers = [result for result in analysis_results.values() 
                      if result['attention_type'] == 'temporal']
    
    summary = {
        'total_layers': len(analysis_results),
        'spatial_layers': len(spatial_layers),
        'temporal_layers': len(temporal_layers),
    }
    
    if spatial_layers:
        summary['avg_spatial_entropy'] = np.mean([layer['attention_entropy'] for layer in spatial_layers])
        summary['avg_spatial_locality'] = np.mean([layer.get('spatial_locality', 0) for layer in spatial_layers])
        summary['avg_self_attention'] = np.mean([layer['self_attention_strength'] for layer in spatial_layers])
    
    if temporal_layers:
        summary['avg_temporal_entropy'] = np.mean([layer['attention_entropy'] for layer in temporal_layers])
        summary['avg_temporal_locality'] = np.mean([layer.get('temporal_locality', 0) for layer in temporal_layers])
        summary['avg_temporal_bias'] = np.mean([layer.get('future_vs_past_bias', 0) for layer in temporal_layers])
    
    return summary


def print_attention_summary(results: Dict):
    """Print a human-readable summary of attention analysis"""
    
    if not results:
        print("No attention analysis results to display")
        return
    
    print("IRASim Attention Analysis Summary")
    print("=" * 40)
    
    model_info = results.get('model_info', {})
    print(f"Model Type: {model_info.get('extras', 'Unknown')} ({'Frame-level' if model_info.get('extras') == 3 else 'Video-level' if model_info.get('extras') == 5 else 'Unknown'})")
    print(f"Dataset: {model_info.get('dataset', 'Unknown')}")
    print(f"Video Shape: {model_info.get('video_shape', 'Unknown')}")
    print(f"Has Actions: {model_info.get('has_actions', False)}")
    print(f"Attention Layers: {model_info.get('num_attention_layers', 0)}")
    
    summary = results.get('summary', {})
    if summary:
        print(f"\\nAttention Patterns:")
        print(f"- Spatial layers: {summary.get('spatial_layers', 0)}")
        print(f"- Temporal layers: {summary.get('temporal_layers', 0)}")
        
        if 'avg_spatial_entropy' in summary:
            print(f"- Average spatial entropy: {summary['avg_spatial_entropy']:.3f}")
            print(f"- Average spatial locality: {summary.get('avg_spatial_locality', 0):.3f}")
        
        if 'avg_temporal_entropy' in summary:
            print(f"- Average temporal entropy: {summary['avg_temporal_entropy']:.3f}")
            print(f"- Average temporal locality: {summary.get('avg_temporal_locality', 0):.3f}")
            print(f"- Average temporal bias: {summary.get('avg_temporal_bias', 0):.3f}")
    
    conditioning = results.get('conditioning_info', {})
    if conditioning:
        print(f"\\nConditioning Information:")
        if 'timestep_norm' in conditioning:
            print(f"- Timestep embedding norm: {conditioning['timestep_norm']:.3f}")
        if 'action_norm' in conditioning:
            print(f"- Action embedding norm: {conditioning['action_norm']:.3f}")
    
    print("\\nLayer Details:")
    for layer_name, layer_data in results.get('layer_analyses', {}).items():
        print(f"  {layer_name} ({layer_data['attention_type']}):")
        print(f"    - Sequence length: {layer_data['sequence_length']}")
        print(f"    - Attention entropy: {layer_data['attention_entropy']:.3f}")
        print(f"    - Self attention: {layer_data['self_attention_strength']:.3f}")
        
        if 'spatial_locality' in layer_data:
            print(f"    - Spatial locality: {layer_data['spatial_locality']:.3f}")
        if 'temporal_locality' in layer_data:
            print(f"    - Temporal locality: {layer_data['temporal_locality']:.3f}")
        if 'future_vs_past_bias' in layer_data:
            print(f"    - Temporal bias: {layer_data['future_vs_past_bias']:.3f}")