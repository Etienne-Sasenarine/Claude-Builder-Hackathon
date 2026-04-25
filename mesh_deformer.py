"""
MindSculpt - Real-time Emotional Sculpting App
3D Mesh Deformation System - Real-time emotional state visualization
"""

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

import numpy as np
import trimesh
from typing import Dict, Tuple
import copy


class MeshDeformer:
    """
    Deforms a trimesh icosphere based on emotional state.
    
    Emotional parameters:
    - agitation: Controls spike intensity (high agitation = more spikes)
    - chaos: Controls Perlin noise amplitude (high chaos = more irregular surface)
    - openness: Controls overall scale and bloom effect (high openness = larger, brighter)
    - withdrawal: Controls contraction and color desaturation (high withdrawal = smaller, desaturated)
    """
    
    def __init__(self, subdivision: int = 3, radius: float = 1.0):
        self.subdivision = subdivision
        self.base_radius = radius
        
        # Create base icosphere
        self.base_mesh = trimesh.creation.icosphere(
            subdivisions=subdivision,
            radius=radius
        )
        
        # Store original vertices for deformation reference
        self.original_vertices = self.base_mesh.vertices.copy()
        self.original_normals = self.base_mesh.vertex_normals.copy()
        
        # Current emotional state
        self.current_state = {
            'agitation': 0.0,
            'openness': 0.5,
            'chaos': 0.0,
            'withdrawal': 0.0
        }
        
        # Smoothing parameters
        self.lerp_factor = 0.15  # How quickly mesh responds to changes
        
        # Perlin noise offset for animation
        self.noise_offset = 0.0
        
        # Color palette
        self.base_color = np.array([0.9, 0.4, 0.6])  # Warm pink
        self.withdrawal_color = np.array([0.3, 0.3, 0.4])  # Desaturated gray-blue
        
    def update(self, emotional_state: Dict[str, float], delta_time: float = 0.016):
        """
        Update mesh deformation based on emotional state.
        
        Args:
            emotional_state: Dict with keys 'agitation', 'openness', 'chaos', 'withdrawal'
            delta_time: Time since last update (for animation)
        """
        # Lerp towards target state for smooth transitions
        for key in self.current_state:
            target = emotional_state.get(key, 0.5)
            self.current_state[key] += (target - self.current_state[key]) * self.lerp_factor
            
        # Apply deformations
        self._deform_mesh()
        
        # Update noise offset for animation
        self.noise_offset += delta_time * 0.5
        
    def _deform_mesh(self):
        """Apply all deformations to the mesh."""
        vertices = self.original_vertices.copy()
        
        # Get current emotional values
        agitation = self.current_state['agitation']
        openness = self.current_state['openness']
        chaos = self.current_state['chaos']
        withdrawal = self.current_state['withdrawal']
        
        # 1. Apply spike deformation (agitation)
        if agitation > 0.01:
            vertices = self._apply_spikes(vertices, agitation)
            
        # 2. Apply Perlin noise (chaos)
        if chaos > 0.01:
            vertices = self._apply_chaos_noise(vertices, chaos)
            
        # 3. Apply scale (openness)
        scale = 0.8 + openness * 0.6  # Range: 0.8 to 1.4
        vertices *= scale
        
        # 4. Apply contraction (withdrawal)
        contraction = 1.0 - withdrawal * 0.3  # Range: 1.0 to 0.7
        vertices *= contraction
        
        # Update mesh vertices
        self.base_mesh.vertices = vertices
        
        # Recompute normals for proper lighting (set to None to trigger auto-recompute)
        self.base_mesh.vertex_normals = None
        
        # Update colors based on withdrawal
        self._update_colors(withdrawal)
        
    def _apply_spikes(self, vertices: np.ndarray, intensity: float) -> np.ndarray:
        """Apply spike deformations based on agitation."""
        normals = self.original_normals
        
        # Create spike pattern based on vertex positions
        num_vertices = len(vertices)
        
        # Random-ish but deterministic spike pattern
        np.random.seed(42)
        spike_mask = np.random.rand(num_vertices)
        spike_mask = (spike_mask > 0.7).astype(float)  # 30% of vertices get spikes
        
        # Spike height based on agitation
        spike_height = intensity * 0.3
        
        # Apply spikes along normal direction
        for i in range(num_vertices):
            if spike_mask[i] > 0:
                # Add spike
                vertices[i] += normals[i] * spike_height * np.sin(self.noise_offset * 10 + i)
                
        return vertices
        
    def _apply_chaos_noise(self, vertices: np.ndarray, intensity: float) -> np.ndarray:
        """Apply Perlin-like noise for chaotic surface."""
        normals = self.original_normals
        
        # Simple noise approximation using sine waves
        num_vertices = len(vertices)
        
        # Multiple frequency noise
        noise_scale = intensity * 0.2
        
        for i in range(num_vertices):
            x, y, z = vertices[i]
            
            # Multi-octave noise
            noise = (
                np.sin(x * 3 + self.noise_offset) * 0.5 +
                np.sin(y * 5 + self.noise_offset * 1.3) * 0.3 +
                np.sin(z * 7 + self.noise_offset * 0.7) * 0.2
            )
            
            # Apply noise along normal
            vertices[i] += normals[i] * noise * noise_scale
            
        return vertices
        
    def _update_colors(self, withdrawal: float):
        """Update vertex colors based on withdrawal state."""
        # Interpolate between base color and desaturated color
        color = self.base_color * (1 - withdrawal) + self.withdrawal_color * withdrawal
        
        # Apply to all vertices
        self.base_mesh.visual.vertex_colors = np.tile(
            (color * 255).astype(np.uint8),
            (len(self.base_mesh.vertices), 1)
        )
        
    def get_mesh(self) -> trimesh.Trimesh:
        """Get the current deformed mesh."""
        return self.base_mesh
        
    def get_state(self) -> Dict[str, float]:
        """Get current emotional state."""
        return self.current_state.copy()
        
    def reset(self):
        """Reset to base state."""
        self.current_state = {
            'agitation': 0.0,
            'openness': 0.5,
            'chaos': 0.0,
            'withdrawal': 0.0
        }
        self._deform_mesh()


class MeshRenderer:
    """Renders the mesh using pyrender (or fallback to simple visualization)."""
    
    def __init__(self, mesh: trimesh.Trimesh):
        self.mesh = mesh
        
        # Try to use pyrender if available
        try:
            import pyrender
            self.use_pyrender = True
            self.pyrender = pyrender
            
            # Create scene
            self.scene = pyrender.Scene()
            
            # Add mesh
            self.mesh_node = pyrender.Mesh(
                pyrender.Geometry(
                    mesh.vertices,
                    mesh.faces,
                    vertex_colors=True
                )
            )
            self.scene.add(self.mesh_node)
            
            # Add camera
            camera = pyrender.PerspectiveCamera(
                yfov=np.pi / 3.0,
                aspectRatio=1.0
            )
            self.camera_node = self.scene.add(
                camera,
                pose=np.eye(4)
            )
            
            # Add light
            light = pyrender.DirectionalLight(
                color=np.ones(3),
                intensity=1.0
            )
            self.scene.add(light, pose=np.eye(4))
            
            # Create renderer
            self.renderer = pyrender.OffscreenRenderer(640, 480)
            
        except ImportError:
            self.use_pyrender = False
            print("pyrender not available, using fallback renderer")
            
    def render(self) -> np.ndarray:
        """Render the mesh and return image."""
        if self.use_pyrender:
            try:
                color, depth = self.renderer.render(
                    self.scene,
                    flags=pyrender.RenderFlags.RGBA
                )
                return color
            except Exception as e:
                print(f"Render error: {e}")
                
        # Fallback: return mesh info
        return np.zeros((480, 640, 3), dtype=np.uint8)
        
    def update_mesh(self, mesh: trimesh.Trimesh):
        """Update the rendered mesh."""
        self.mesh = mesh
        
        if self.use_pyrender:
            # Remove old mesh
            self.scene.remove(self.mesh_node)
            
            # Add new mesh
            self.mesh_node = self.pyrender.Mesh(
                self.pyrender.Geometry(
                    mesh.vertices,
                    mesh.faces,
                    vertex_colors=True
                )
            )
            self.scene.add(self.mesh_node)


def create_emotional_mesh(subdivision: int = 3) -> Tuple[MeshDeformer, trimesh.Trimesh]:
    """Create an emotional mesh deformation system."""
    deformer = MeshDeformer(subdivision=subdivision)
    return deformer, deformer.get_mesh()


if __name__ == "__main__":
    # Test the mesh deformation
    deformer, mesh = create_emotional_mesh()
    
    print(f"Created mesh with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces")
    
    # Test different emotional states
    test_states = [
        {'agitation': 0.8, 'openness': 0.3, 'chaos': 0.5, 'withdrawal': 0.2},
        {'agitation': 0.1, 'openness': 0.9, 'chaos': 0.1, 'withdrawal': 0.0},
        {'agitation': 0.3, 'openness': 0.2, 'chaos': 0.8, 'withdrawal': 0.7},
    ]
    
    for state in test_states:
        deformer.update(state)
        print(f"State: {state}")
        print(f"  Current: {deformer.get_state()}")
