# FPGA Hand Gesture Recognition

Hand gesture recognition using deep learning with FPGA deployment.

## Project Structure

```
FPGA_HandGesuture/
├── hand_dl.py           # Deep learning model training script
├── requirements.txt     # Python dependencies
└── .gitignore
```

## Installation

```bash
git clone https://github.com/kaushiknaik9/FPGA_HandGesuture.git
cd FPGA_HandGesuture

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python hand_dl.py
```

## Features

- CNN-based hand gesture classification
- Support for digit recognition (0-9)
- Model training and evaluation
- Prepared for FPGA deployment

## Future Work

- FPGA implementation using Vivado/Vitis
- Model quantization and optimization
- Real-time inference on FPGA board
- Integration with hardware accelerators

## License

MIT
