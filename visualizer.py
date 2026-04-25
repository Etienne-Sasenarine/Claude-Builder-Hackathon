"""
MindSculpt - Simple Visualization
Fallback visualization using matplotlib for 3D mesh display
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import threading
import time


class SimpleVisualizer:
    """
    Simple 3D visualization using matplotlib.
    Used as fallback when pyrender is not available.
    """
    
    def __init__(self, mesh_deformer, update_interval=50):
        self.deformer = mesh_deformer
        self.update_interval = update_interval
        self.running = False
        self.fig = None
        self.ax = None
        self.scatter = None
        
    def start(self):
        """Start visualization in background thread."""
        self.running = True
        self.thread = threading.Thread(target=self._run)
        self.thread.daemon = True
        self.thread.start()
        
    def _run(self):
        """Run matplotlib visualization."""
        # Set up figure
        self.fig = plt.figure(figsize=(10, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Initial plot
        mesh = self.deformer.get_mesh()
        vertices = mesh.vertices
        colors = mesh.visual.vertex_colors[:, :3] / 255.0
        
        self.scatter = self.ax.scatter(
            vertices[:, 0], 
            vertices[:, 1], 
            vertices[:, 2],
            c=colors,
            s=20,
            depthshade=True
        )
        
        # Set axis limits
        self.ax.set_xlim([-1.5, 1.5])
        self.ax.set_ylim([-1.5, 1.5])
        self.ax.set_zlim([-1.5, 1.5])
        
        # Remove axes for cleaner look
        self.ax.axis('off')
        
        plt.title('MindSculpt - Emotional State', fontsize=14)
        
        # Animation update
        def update(frame):
            if not self.running:
                return
                
            mesh = self.deformer.get_mesh()
            vertices = mesh.vertices
            colors = mesh.visual.vertex_colors[:, :3] / 255.0
            
            # Update scatter plot
            self.scatter._offsets3d = (
                vertices[:, 0],
                vertices[:, 1],
                vertices[:, 2]
            )
            self.scatter.set_color(colors)
            
            # Update title with current state
            state = self.deformer.get_state()
            title = (f"MindSculpt\n"
                    f"Agitation: {state['agitation']:.2f} | "
                    f"Openness: {state['openness']:.2f}\n"
                    f"Chaos: {state['chaos']:.2f} | "
                    f"Withdrawal: {state['withdrawal']:.2f}")
            self.ax.set_title(title, fontsize=10)
            
            return self.scatter,
            
        anim = FuncAnimation(
            self.fig, 
            update, 
            interval=self.update_interval,
            blit=False
        )
        
        plt.show()
        
    def stop(self):
        """Stop visualization."""
        self.running = False
        if self.fig:
            plt.close(self.fig)


def create_visualizer(mesh_deformer):
    """Create a simple visualizer for the mesh."""
    return SimpleVisualizer(mesh_deformer)


if __name__ == "__main__":
    # Test visualization
    from mesh_deformer import MeshDeformer
    
    deformer = MeshDeformer()
    
    # Simulate some emotional states
    states = [
        {'agitation': 0.0, 'openness': 0.5, 'chaos': 0.0, 'withdrawal': 0.0},
        {'agitation': 0.5, 'openness': 0.7, 'chaos': 0.3, 'withdrawal': 0.1},
        {'agitation': 0.8, 'openness': 0.3, 'chaos': 0.6, 'withdrawal': 0.4},
        {'agitation': 0.2, 'openness': 0.9, 'chaos': 0.1, 'withdrawal': 0.0},
    ]
    
    print("Testing mesh deformation...")
    for i, state in enumerate(states):
        deformer.update(state)
        mesh = deformer.get_mesh()
        print(f"State {i+1}: {state}")
        print(f"  Vertices: {len(mesh.vertices)}, Faces: {len(mesh.faces)}")
        
    print("\nVisualization test complete.")