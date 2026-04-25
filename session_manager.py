"""
MindSculpt - Real-time Emotional Sculpting App
Session Manager - Handles session state, snapshots, and history
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class EmotionalSnapshot:
    """A snapshot of emotional state at a point in time."""
    timestamp: float  # Seconds since session start
    agitation: float
    openness: float
    chaos: float
    withdrawal: float
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class SessionSummary:
    """Summary of a complete session."""
    session_id: str
    start_time: str
    duration: float  # seconds
    
    # Start state (first 5 seconds averaged)
    start_agitation: float
    start_openness: float
    start_chaos: float
    start_withdrawal: float
    
    # End state (last 5 seconds averaged)
    end_agitation: float
    end_openness: float
    end_chaos: float
    end_withdrawal: float
    
    # Peak values
    peak_agitation: float
    peak_openness: float
    peak_chaos: float
    peak_withdrawal: float
    
    # Overall trend
    trend: str  # "escalating", "settling", "stable", "fluctuating"
    
    # Claude reflection
    reflection: Optional[str] = None
    question: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)


class SessionManager:
    """
    Manages session state, snapshots, and history.
    
    - Takes snapshots every 10 seconds during session
    - Computes session summary at end
    - Maintains cross-session history
    """
    
    SNAPSHOT_INTERVAL = 10.0  # seconds
    SESSION_DURATION = 120.0  # 2 minutes
    
    def __init__(self, history_dir: str = "session_history"):
        self.history_dir = history_dir
        self.current_session_id = None
        self.session_start_time = None
        self.snapshots: List[EmotionalSnapshot] = []
        self.last_snapshot_time = 0.0
        self.session_history: List[SessionSummary] = []
        
        # Create history directory
        os.makedirs(history_dir, exist_ok=True)
        
        # Load previous session history
        self._load_history()
        
    def start_session(self) -> str:
        """Start a new session and return session ID."""
        self.current_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_start_time = datetime.now().isoformat()
        self.snapshots = []
        self.last_snapshot_time = 0.0
        
        print(f"Started session: {self.current_session_id}")
        return self.current_session_id
        
    def take_snapshot(self, emotional_state: Dict[str, float], 
                      elapsed_time: float) -> bool:
        """
        Take a snapshot if enough time has passed.
        
        Args:
            emotional_state: Current emotional state
            elapsed_time: Seconds since session start
            
        Returns:
            True if snapshot was taken
        """
        if elapsed_time - self.last_snapshot_time >= self.SNAPSHOT_INTERVAL:
            snapshot = EmotionalSnapshot(
                timestamp=elapsed_time,
                agitation=emotional_state.get('agitation', 0.0),
                openness=emotional_state.get('openness', 0.5),
                chaos=emotional_state.get('chaos', 0.0),
                withdrawal=emotional_state.get('withdrawal', 0.0)
            )
            self.snapshots.append(snapshot)
            self.last_snapshot_time = elapsed_time
            
            print(f"Snapshot taken at {elapsed_time:.1f}s: {emotional_state}")
            return True
            
        return False
        
    def end_session(self, final_state: Dict[str, float], duration: Optional[float] = None) -> SessionSummary:
        """
        End the current session and compute summary.
        
        Args:
            final_state: Final emotional state
            
        Returns:
            SessionSummary with all computed data
        """
        if self.current_session_id is None:
            raise RuntimeError("No active session")
            
        duration = float(duration if duration is not None else self.SESSION_DURATION)
        
        # Compute start state (first 5 seconds)
        start_snapshots = [s for s in self.snapshots if s.timestamp <= 5.0]
        if start_snapshots:
            start_agitation = np.mean([s.agitation for s in start_snapshots])
            start_openness = np.mean([s.openness for s in start_snapshots])
            start_chaos = np.mean([s.chaos for s in start_snapshots])
            start_withdrawal = np.mean([s.withdrawal for s in start_snapshots])
        else:
            # Use first available snapshot or default
            if self.snapshots:
                s = self.snapshots[0]
                start_agitation = s.agitation
                start_openness = s.openness
                start_chaos = s.chaos
                start_withdrawal = s.withdrawal
            else:
                start_agitation = final_state.get('agitation', 0.0)
                start_openness = final_state.get('openness', 0.5)
                start_chaos = final_state.get('chaos', 0.0)
                start_withdrawal = final_state.get('withdrawal', 0.0)
                
        # Compute end state (last 5 seconds)
        end_snapshots = [s for s in self.snapshots if s.timestamp >= duration - 5.0]
        if end_snapshots:
            end_agitation = np.mean([s.agitation for s in end_snapshots])
            end_openness = np.mean([s.openness for s in end_snapshots])
            end_chaos = np.mean([s.chaos for s in end_snapshots])
            end_withdrawal = np.mean([s.withdrawal for s in end_snapshots])
        else:
            end_agitation = final_state.get('agitation', 0.0)
            end_openness = final_state.get('openness', 0.5)
            end_chaos = final_state.get('chaos', 0.0)
            end_withdrawal = final_state.get('withdrawal', 0.0)
            
        # Compute peak values
        peak_agitation = max([s.agitation for s in self.snapshots]) if self.snapshots else final_state.get('agitation', 0.0)
        peak_openness = max([s.openness for s in self.snapshots]) if self.snapshots else final_state.get('openness', 0.5)
        peak_chaos = max([s.chaos for s in self.snapshots]) if self.snapshots else final_state.get('chaos', 0.0)
        peak_withdrawal = max([s.withdrawal for s in self.snapshots]) if self.snapshots else final_state.get('withdrawal', 0.0)
        
        # Determine trend
        trend = self._compute_trend(start_agitation, end_agitation, 
                                     start_openness, end_openness,
                                     start_chaos, end_chaos,
                                     start_withdrawal, end_withdrawal)
        
        # Create summary
        summary = SessionSummary(
            session_id=self.current_session_id,
            start_time=self.session_start_time,
            duration=duration,
            start_agitation=start_agitation,
            start_openness=start_openness,
            start_chaos=start_chaos,
            start_withdrawal=start_withdrawal,
            end_agitation=end_agitation,
            end_openness=end_openness,
            end_chaos=end_chaos,
            end_withdrawal=end_withdrawal,
            peak_agitation=peak_agitation,
            peak_openness=peak_openness,
            peak_chaos=peak_chaos,
            peak_withdrawal=peak_withdrawal,
            trend=trend
        )
        
        # Save session
        self._save_session(summary)
        self.session_history.append(summary)
        
        print(f"Session ended: {self.current_session_id}")
        print(f"  Trend: {trend}")
        print(f"  Start: agitation={start_agitation:.2f}, openness={start_openness:.2f}")
        print(f"  End: agitation={end_agitation:.2f}, openness={end_openness:.2f}")
        
        self.current_session_id = None
        return summary
        
    def _compute_trend(self, 
                       start_agitation: float, end_agitation: float,
                       start_openness: float, end_openness: float,
                       start_chaos: float, end_chaos: float,
                       start_withdrawal: float, end_withdrawal: float) -> str:
        """Compute overall trend from start to end state."""
        
        # Calculate changes
        agitation_change = end_agitation - start_agitation
        openness_change = end_openness - start_openness
        chaos_change = end_chaos - start_chaos
        withdrawal_change = end_withdrawal - start_withdrawal
        
        # Average change
        avg_change = (agitation_change + chaos_change + withdrawal_change - openness_change) / 4
        
        if avg_change > 0.15:
            return "escalating"
        elif avg_change < -0.15:
            return "settling"
        else:
            # Check for fluctuation
            if len(self.snapshots) > 2:
                values = [s.agitation + s.chaos + s.withdrawal for s in self.snapshots]
                variance = np.var(values)
                if variance > 0.1:
                    return "fluctuating"
                    
            return "stable"
            
    def _save_session(self, summary: SessionSummary):
        """Save session summary to file."""
        filepath = os.path.join(self.history_dir, f"{summary.session_id}.json")
        with open(filepath, 'w') as f:
            json.dump(summary.to_dict(), f, indent=2)
            
    def _load_history(self):
        """Load previous session history."""
        if not os.path.exists(self.history_dir):
            return
            
        for filename in os.listdir(self.history_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.history_dir, filename)
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        summary = SessionSummary(**data)
                        self.session_history.append(summary)
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
                    
        print(f"Loaded {len(self.session_history)} previous sessions")
        
    def get_recent_sessions(self, n: int = 5) -> List[SessionSummary]:
        """Get the N most recent sessions."""
        return self.session_history[-n:]
        
    def get_session_arc_data(self) -> Dict:
        """Get full arc data for Claude API."""
        if not self.snapshots:
            return {}
            
        return {
            'snapshots': [s.to_dict() for s in self.snapshots],
            'start_state': {
                'agitation': self.snapshots[0].agitation,
                'openness': self.snapshots[0].openness,
                'chaos': self.snapshots[0].chaos,
                'withdrawal': self.snapshots[0].withdrawal
            },
            'end_state': {
                'agitation': self.snapshots[-1].agitation,
                'openness': self.snapshots[-1].openness,
                'chaos': self.snapshots[-1].chaos,
                'withdrawal': self.snapshots[-1].withdrawal
            },
            'peak_values': {
                'agitation': max(s.agitation for s in self.snapshots),
                'openness': max(s.openness for s in self.snapshots),
                'chaos': max(s.chaos for s in self.snapshots),
                'withdrawal': max(s.withdrawal for s in self.snapshots)
            }
        }


if __name__ == "__main__":
    # Test session manager
    manager = SessionManager()
    
    # Simulate a session
    session_id = manager.start_session()
    
    # Simulate snapshots
    import time
    for i in range(12):  # 2 minutes, every 10 seconds
        state = {
            'agitation': 0.3 + i * 0.05,
            'openness': 0.5 - i * 0.02,
            'chaos': 0.2 + (i % 3) * 0.1,
            'withdrawal': 0.3 - i * 0.01
        }
        manager.take_snapshot(state, i * 10.0)
        
    # End session
    final_state = {'agitation': 0.6, 'openness': 0.3, 'chaos': 0.5, 'withdrawal': 0.2}
    summary = manager.end_session(final_state)
    
    print(f"\nSession summary: {summary.to_dict()}")
