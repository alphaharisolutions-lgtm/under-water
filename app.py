import gradio as gr
import torch
import cv2
import numpy as np
import os
import time
from datetime import datetime
from PIL import Image
try:
    import plotly.graph_objects as go
    import plotly.express as px
except ImportError:
    # Fallback if plotly not installed
    go = None
    px = None

from src.model import ResidualUNet
from src.variational import VariationalEnhancer
from src.utils import get_device

# Premium Light Theme CSS (Enhanced for Analytics)
premium_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&family=JetBrains+Mono&display=swap');

:root {
    --primary: #0077be;
    --secondary: #00a8cc;
    --accent: #00d2d3;
    --bg-light: #f1f5f9;
    --panel-bg: #ffffff;
    --border: #e2e8f0;
    --text-main: #0f172a;
    --text-muted: #64748b;
}

body, .gradio-container {
    background-color: var(--bg-light) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text-main) !important;
}

.premium-header {
    background: linear-gradient(135deg, #0284c7 0%, #06b6d4 100%);
    padding: 3rem 2rem;
    border-radius: 24px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 25px rgba(2, 132, 199, 0.2);
    text-align: center;
}

.premium-header h1 {
    font-size: 3.5rem !important;
    font-weight: 800 !important;
    color: white !important;
    margin-bottom: 0.5rem;
}

.analytics-card {
    background: white;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid var(--border);
    box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
    height: 100%;
}

.stat-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 1rem;
    margin-top: 1rem;
}

.stat-item {
    background: #f8fafc;
    padding: 1rem;
    border-radius: 12px;
    border: 1px solid #f1f5f9;
}

.stat-value {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--primary);
}

.stat-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.pipeline-flow {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 1.5rem;
    background: white;
    border-radius: 20px;
    margin: 1.5rem 0;
    border: 1px solid var(--border);
}

.flow-step {
    text-align: center;
    flex: 1;
}

.flow-step i {
    font-size: 1.5rem;
    color: var(--primary);
}

/* Hiding Gradio Branding and Logo */
footer {display: none !important;}
.gradio-container footer {display: none !important;}
.logo {display: none !important;}
"""

class AnalyticRestorationUI:
    def __init__(self, checkpoint_path='checkpoints/best_model.pth'):
        self.device = get_device()
        self.enhancer = VariationalEnhancer()
        self.model = ResidualUNet(n_channels=3, n_classes=3).to(self.device)
        self.model_loaded = False
        if os.path.exists(checkpoint_path):
            try:
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                self.model.eval()
                self.model_loaded = True
            except: pass

    def create_plots(self, v_time, m_time):
        if not go: return None, None
        
        # Latency Pie Chart
        fig_pie = go.Figure(data=[go.Pie(
            labels=['Variational Engine', 'Neural Refinement'],
            values=[v_time, m_time],
            hole=.6,
            marker_colors=['#0ea5e9', '#8b5cf6']
        )])
        fig_pie.update_layout(
            margin=dict(t=0, b=0, l=0, r=0),
            showlegend=True,
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )

        # Resolution Impact Simulation Plot
        resolutions = [256, 512, 1024, 2048]
        times = [v_time * (r/512)**2 for r in resolutions]
        
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=resolutions, y=times,
            mode='lines+markers',
            line=dict(color='#0ea5e9', width=4),
            name='Est. Latency'
        ))
        fig_line.update_layout(
            margin=dict(t=20, b=20, l=20, r=20),
            xaxis_title="Input Resolution (px)",
            yaxis_title="Execution Time (s)",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        
        return fig_pie, fig_line

    def process_with_stats(self, input_img):
        if input_img is None: return [None]*7
        
        h, w = input_img.shape[:2]
        start_total = time.time()
        
        # 1. Physical Stage
        v_start = time.time()
        img_bgr = cv2.cvtColor(input_img, cv2.COLOR_RGB2BGR)
        variational_out, transmission = self.enhancer.process(image_numpy=img_bgr)
        v_time = time.time() - v_start
        
        # Visuals
        variational_rgb = (variational_out * 255).astype(np.uint8)
        trans_vis = cv2.applyColorMap((transmission * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        trans_vis = cv2.cvtColor(trans_vis, cv2.COLOR_BGR2RGB)

        # 2. Neural Stage
        m_start = time.time()
        final_rgb = variational_rgb
        if self.model_loaded:
            input_resized = cv2.resize(variational_out, (256, 256))
            input_tensor = torch.from_numpy(input_resized.transpose((2, 0, 1))).unsqueeze(0).float().to(self.device)
            with torch.no_grad():
                res = self.model(input_tensor)
            final_np = res.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            final_rgb = cv2.resize((np.clip(final_np, 0, 1) * 255).astype(np.uint8), (w, h))
        m_time = time.time() - m_start
        
        total_time = time.time() - start_total
        
        # Create Plots
        pie_plot, line_plot = self.create_plots(v_time, m_time)
        
        res_info = f"{w} × {h}"
        pixels = (w * h) / 1e6
        
        stats_html = f"""
        <div class="stat-grid">
            <div class="stat-item"><div class="stat-label">Resolution</div><div class="stat-value">{res_info}</div></div>
            <div class="stat-item"><div class="stat-label">Total Time</div><div class="stat-value">{total_time:.3f}s</div></div>
            <div class="stat-item"><div class="stat-label">MegaPixels</div><div class="stat-value">{pixels:.2f} MP</div></div>
            <div class="stat-item"><div class="stat-label">GPU/CPU</div><div class="stat-value">{self.device.type.upper()}</div></div>
        </div>
        """
        
        return trans_vis, variational_rgb, final_rgb, pie_plot, line_plot, stats_html, input_img

def build_app():
    ui = AnalyticRestorationUI()
    
    with gr.Blocks(title="AI Analytics System") as app:
        gr.HTML("""
        <div class="premium-header">
            <h1>DeepSea Analytics Core</h1>
            <p>High-Precision Hybrid Image Restoration & Performance Profiling</p>
        </div>
        """)

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("### DATA INPUT")
                    in_img = gr.Image(label="Source", type="numpy")
                    run_btn = gr.Button("EXECUTE FULL PIPELINE", variant="primary")
                
                gr.Markdown("### REAL-TIME METRICS")
                metrics_out = gr.HTML("<div class='stat-grid'><div class='stat-item'>Waiting for input...</div></div>")
            
            with gr.Column(scale=2):
                with gr.Tabs() as tabs:
                    with gr.Tab("RESTORATION RESULT"):
                        final_out = gr.Image(label="Enhanced Output", interactive=False)
                    
                    with gr.Tab("PERFORMANCE ANALYTICS"):
                        with gr.Row():
                            with gr.Column():
                                gr.Markdown("**Latency Breakdown**")
                                pie_chart = gr.Plot()
                            with gr.Column():
                                gr.Markdown("**Resolution Scaling (Est.)**")
                                line_chart = gr.Plot()
                    
                    with gr.Tab("PIPELINE INSPECTION"):
                        with gr.Row():
                            p_in = gr.Image(label="Input", scale=1)
                            p_trans = gr.Image(label="Transmission Map", scale=1)
                        with gr.Row():
                            p_vari = gr.Image(label="Variational Coarse", scale=1)
                            p_final = gr.Image(label="Neural Final", scale=1)

        run_btn.click(
            ui.process_with_stats, 
            inputs=in_img, 
            outputs=[p_trans, p_vari, final_out, pie_chart, line_chart, metrics_out, p_in]
        )

    return app

if __name__ == "__main__":
    # Ensure plotly is present
    try:
        import plotly
    except ImportError:
        os.system("pip install plotly")
        
    demo = build_app()
    # Using CSS triggers to hide branding/logo while keeping launch params simple for compatibility
    demo.launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        css=premium_css,
        favicon_path="favicon.png"
    )
