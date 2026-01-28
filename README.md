# SAM 2 PaperAgent

A Paper2Agent implementation for [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/abs/2408.00714) (Ravi et al., 2024) - Meta's foundation model for promptable visual segmentation.

## About SAM 2

SAM 2 extends the Segment Anything Model to video by treating images as single-frame videos. Key features:
- Transformer architecture with **streaming memory** for real-time video processing
- Automatic mask generation without manual prompts
- 6x faster than original SAM with better accuracy
- Supports clicks, boxes, and mask prompts

## Folder Structure

```
my_SAM2_agent/
├── mcp/
│   ├── sam2_mcp.py                              # MCP server entry point
│   ├── requirements.txt                         # Python dependencies
│   └── tools/
│       └── automatic_mask_generator_example.py  # Mask generation tools
├── figures/                                     # Reproduced and new analysis figures
│   ├── figure1_architecture.png                 # SAM 2 architecture diagram
│   ├── figure2_performance.png                  # Performance comparison
│   ├── figure3_dataset.png                      # SA-V dataset statistics
│   ├── new_plot1_scaling.png                    # NEW: Data scaling analysis
│   └── new_plot2_tradeoff.png                   # NEW: Quality-speed tradeoff
└── tmp/
    ├── inputs/                                  # Input images
    └── outputs/                                 # Generated masks
```

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/my_SAM2_agent.git
cd my_SAM2_agent
```

### 2. Install Dependencies

```bash
pip install fastmcp
```

### 3. Install MCP Server

```bash
fastmcp install gemini-cli ./mcp/sam2_mcp.py --with-requirements ./mcp/requirements.txt
```

### 4. Start the Agent

```bash
gemini
```

## Available Tools

| Tool | Description |
|------|-------------|
| `sam2_generate_masks` | Generate masks with default settings |
| `sam2_generate_masks_advanced` | Fine-tuned control with 12 parameters |

### Advanced Configuration Options
- `points_per_side`: Sampling density (default: 64)
- `pred_iou_thresh`: IoU threshold for quality filtering (default: 0.7)
- `stability_score_thresh`: Stability score threshold (default: 0.92)
- `use_m2m`: Mask-to-mask refinement (default: True)
- `min_mask_region_area`: Minimum mask area (default: 25.0)

## Example Query

```
Segment all objects in the image at ./tmp/inputs/photo.jpg and save the mask overlay.
```

## Reproduced Figures

### Figure 1: SAM 2 Architecture
![Architecture](figures/figure1_architecture.png)

### Figure 2: Performance Comparison
![Performance](figures/figure2_performance.png)

## New Analysis Plots

### Data Scaling Analysis
![Scaling](figures/new_plot1_scaling.png)

### Quality-Speed Tradeoff
![Tradeoff](figures/new_plot2_tradeoff.png)

## Paper Analysis

### Issues Identified in the Paper

1. **Overstated 8.4x speedup claim** - Compares different annotation tasks (full masks vs click refinements)
2. **Unfair baseline comparisons** - Modified competing methods for comparison
3. **Internal dataset not released** - 62.9K videos used but not publicly available
4. **Narrow fairness evaluation** - Only tested on one dataset, one category, two demographics
5. **Missing simple baseline** - No frame-by-frame SAM comparison provided

### Agent Limitations

The MCP agent only exposes automatic mask generation, missing SAM 2's core innovations:
- No video sequence processing
- No streaming memory features
- No interactive prompts (clicks, boxes)
- No multi-frame tracking

## References

- [SAM 2 Paper (arXiv)](https://arxiv.org/abs/2408.00714)
- [SAM 2 GitHub](https://github.com/facebookresearch/sam2)
- [Meta AI SAM 2](https://ai.meta.com/sam2/)

---
Created for CS 277 Paper2Agent Assignment
