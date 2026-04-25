"""
MindSculpt - Real-time Emotional Sculpting App
Claude API Integration - Session reflections and cross-session analysis
"""

import os
from typing import Dict, List, Optional
from dataclasses import dataclass

from bootstrap import ensure_user_site_on_path

ensure_user_site_on_path()

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    anthropic = None
    ANTHROPIC_AVAILABLE = False


# Default API key from environment or placeholder
DEFAULT_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


@dataclass
class ClaudeResponse:
    """Response from Claude API."""
    reflection: str  # 2-3 sentences of warm non-clinical reflection
    question: str    # One gentle open-ended question


class ClaudeIntegration:
    """
    Handles Claude API integration for:
    1. Session-end reflection (single session)
    2. Cross-session analysis (multiple sessions)
    """
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or DEFAULT_API_KEY
        self.client = None
        
        if self.api_key and ANTHROPIC_AVAILABLE:
            try:
                self.client = anthropic.Anthropic(api_key=self.api_key)
            except Exception as e:
                print(f"Failed to initialize Claude client: {e}")
        elif self.api_key and not ANTHROPIC_AVAILABLE:
            print("Anthropic SDK not installed, using fallback reflections")
                
    def is_available(self) -> bool:
        """Check if Claude API is available."""
        return self.client is not None
        
    def reflect_on_session(self, arc_data: Dict, session_summary: Dict) -> ClaudeResponse:
        """
        Generate a reflection on a single session's emotional arc.
        
        Args:
            arc_data: Full arc data from session manager
            session_summary: Session summary dictionary
            
        Returns:
            ClaudeResponse with reflection and question
        """
        if not self.is_available():
            return self._fallback_reflection(arc_data, session_summary)
            
        # Build prompt
        prompt = self._build_session_prompt(arc_data, session_summary)
        
        try:
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}]
            )
            
            text = response.content[0].text
            
            # Parse response
            reflection, question = self._parse_response(text)
            
            return ClaudeResponse(reflection=reflection, question=question)
            
        except Exception as e:
            print(f"Claude API error: {e}")
            return self._fallback_reflection(arc_data, session_summary)
            
    def analyze_cross_session(self, current_session: Dict, 
                               previous_sessions: List[Dict]) -> str:
        """
        Analyze patterns across multiple sessions.
        
        Args:
            current_session: Current session summary
            previous_sessions: List of previous session summaries
            
        Returns:
            Plain-language summary suitable for sharing with clinician
        """
        if not self.is_available():
            return self._fallback_cross_session(current_session, previous_sessions)
            
        # Build prompt
        prompt = self._build_cross_session_prompt(current_session, previous_sessions)
        
        try:
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}]
            )
            
            return response.content[0].text
            
        except Exception as e:
            print(f"Claude API error: {e}")
            return self._fallback_cross_session(current_session, previous_sessions)
            
    def _build_session_prompt(self, arc_data: Dict, session_summary: Dict) -> str:
        """Build prompt for session reflection."""
        
        start = arc_data.get('start_state', {})
        end = arc_data.get('end_state', {})
        peak = arc_data.get('peak_values', {})
        
        prompt = f"""You are a warm, empathetic companion reflecting on someone's emotional expression during a 2-minute creative session.

The person expressed themselves through movement and voice, which was captured as an evolving 3D sculpture. Here's what the session revealed:

**Emotional Arc:**
- Start state: agitation={start.get('agitation', 0):.2f}, openness={start.get('openness', 0.5):.2f}, chaos={start.get('chaos', 0):.2f}, withdrawal={start.get('withdrawal', 0):.2f}
- End state: agitation={end.get('agitation', 0):.2f}, openness={end.get('openness', 0.5):.2f}, chaos={end.get('chaos', 0):.2f}, withdrawal={end.get('withdrawal', 0):.2f}
- Peak values: agitation={peak.get('agitation', 0):.2f}, openness={peak.get('openness', 0):.2f}, chaos={peak.get('chaos', 0):.2f}, withdrawal={peak.get('withdrawal', 0):.2f}
- Overall trend: {session_summary.get('trend', 'stable')}

Please provide:
1. 2-3 sentences of warm, non-clinical reflection on what this emotional arc might tell us about their experience
2. One gentle open-ended question that invites them to reflect further

Remember: You are NOT diagnosing. You are witnessing and reflecting. Keep it brief, warm, and curious."""

        return prompt
        
    def _build_cross_session_prompt(self, current_session: Dict, 
                                     previous_sessions: List[Dict]) -> str:
        """Build prompt for cross-session analysis."""
        
        sessions_text = []
        for i, s in enumerate(previous_sessions):
            sessions_text.append(
                f"Session {i+1}: trend={s.get('trend', 'unknown')}, "
                f"start_agitation={s.get('start_agitation', 0):.2f}, "
                f"end_agitation={s.get('end_agitation', 0):.2f}, "
                f"start_openness={s.get('start_openness', 0.5):.2f}, "
                f"end_openness={s.get('end_openness', 0.5):.2f}"
            )
            
        current_text = (
            f"Current session: trend={current_session.get('trend', 'unknown')}, "
            f"start_agitation={current_session.get('start_agitation', 0):.2f}, "
            f"end_agitation={current_session.get('end_agitation', 0):.2f}, "
            f"start_openness={current_session.get('start_openness', 0.5):.2f}, "
            f"end_openness={current_session.get('end_openness', 0.5):.2f}"
        )
        
        prompt = f"""You are analyzing emotional patterns across multiple sessions for someone who has been using a creative emotional expression tool.

**Previous Sessions:**
{chr(10).join(sessions_text)}

**Current Session:**
{current_text}

Please provide a plain-language summary (2-3 paragraphs) that:
1. Identifies any patterns or trends across sessions
2. Notes what seems consistent and what might be changing
3. Is suitable for sharing with a clinician as context

Keep it observational, not diagnostic. Focus on patterns in emotional expression, not labels or diagnoses."""

        return prompt
        
    def _parse_response(self, text: str) -> tuple:
        """Parse Claude's response into reflection and question."""
        lines = text.strip().split('\n')
        
        reflection_parts = []
        question = ""
        
        for line in lines:
            line = line.strip()
            if line.startswith('Question:') or line.startswith('Q:'):
                question = line.split(':', 1)[1].strip()
            elif line and not line.startswith('#'):
                reflection_parts.append(line)
                
        reflection = ' '.join(reflection_parts)
        
        # If no question found, try to extract last sentence
        if not question and reflection:
            sentences = reflection.split('.')
            if len(sentences) > 1:
                question = sentences[-1].strip()
                reflection = '.'.join(sentences[:-1]) + '.'
                
        return reflection, question
        
    def _fallback_reflection(self, arc_data: Dict, session_summary: Dict) -> ClaudeResponse:
        """Fallback reflection when Claude API is unavailable."""
        
        start = arc_data.get('start_state', {})
        end = arc_data.get('end_state', {})
        trend = session_summary.get('trend', 'stable')
        
        # Simple heuristic-based reflection
        if trend == "escalating":
            reflection = "There was a notable increase in intensity through the session. Your expression grew more animated and engaged as you continued."
            question = "What was happening internally as you felt yourself becoming more expressive?"
        elif trend == "settling":
            reflection = "You seemed to find a sense of calm and grounding as the session progressed. There was a gentle settling into the experience."
            question = "What helped you feel more at ease as you continued?"
        elif trend == "fluctuating":
            reflection = "Your expression moved through different states throughout the session, showing a dynamic range of emotional movement."
            question = "What do you notice about the different states you moved through?"
        else:
            reflection = "You maintained a relatively consistent emotional presence throughout the session, expressing yourself in a steady, balanced way."
            question = "What was your experience like during this steady expression?"
            
        return ClaudeResponse(reflection=reflection, question=question)
        
    def _fallback_cross_session(self, current_session: Dict, 
                                 previous_sessions: List[Dict]) -> str:
        """Fallback cross-session analysis when Claude API is unavailable."""
        
        if not previous_sessions:
            return "This is your first session, so there's not yet enough data to identify patterns. Keep exploring!"
            
        trends = [s.get('trend', 'stable') for s in previous_sessions]
        trends.append(current_session.get('trend', 'stable'))
        
        # Simple pattern detection
        escalating_count = sum(1 for t in trends if t == 'escalating')
        settling_count = sum(1 for t in trends if t == 'settling')
        
        if escalating_count > len(trends) // 2:
            return (
                "Across your sessions, there's a tendency toward increasing intensity and engagement. "
                "You often seem to build toward a more expressive state. "
                "This pattern might be worth exploring - what draws you toward that escalation?"
            )
        elif settling_count > len(trends) // 2:
            return (
                "Across your sessions, there's a consistent settling pattern - you often move toward calm and grounding. "
                "This suggests you may be using this practice as a way to regulate and find balance. "
                "Consider sharing this observation with your clinician."
            )
        else:
            return (
                "Your sessions show a variety of patterns - some escalating, some settling, some stable. "
                "This diversity in your emotional expression is normal and healthy. "
                "The key might be noticing what influences which pattern emerges each time."
            )


def test_claude_integration():
    """Test the Claude integration."""
    integration = ClaudeIntegration()
    
    if not integration.is_available():
        print("Claude API not available, using fallback")
        
    # Test session reflection
    arc_data = {
        'start_state': {'agitation': 0.2, 'openness': 0.6, 'chaos': 0.1, 'withdrawal': 0.3},
        'end_state': {'agitation': 0.5, 'openness': 0.4, 'chaos': 0.4, 'withdrawal': 0.2},
        'peak_values': {'agitation': 0.7, 'openness': 0.8, 'chaos': 0.5, 'withdrawal': 0.4}
    }
    
    session_summary = {'trend': 'escalating'}
    
    response = integration.reflect_on_session(arc_data, session_summary)
    print(f"Reflection: {response.reflection}")
    print(f"Question: {response.question}")
    
    # Test cross-session analysis
    previous = [
        {'trend': 'settling', 'start_agitation': 0.3, 'end_agitation': 0.1, 'start_openness': 0.5, 'end_openness': 0.7},
        {'trend': 'stable', 'start_agitation': 0.2, 'end_agitation': 0.2, 'start_openness': 0.6, 'end_openness': 0.6}
    ]
    
    current = {'trend': 'escalating', 'start_agitation': 0.1, 'end_agitation': 0.4, 'start_openness': 0.5, 'end_openness': 0.4}
    
    analysis = integration.analyze_cross_session(current, previous)
    print(f"\nCross-session analysis: {analysis}")


if __name__ == "__main__":
    test_claude_integration()
