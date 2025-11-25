#!/bin/bash

# Setup script for Pokémon RL World Model Project
# Run this script to install mGBA with Python bindings

echo "=== Pokémon RL World Model Setup ==="
echo "This script will help you set up the required dependencies"
echo ""

# Check if running on Linux/macOS
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    OS="Linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    OS="macOS"
else
    echo "Warning: This script is designed for Linux/macOS"
    echo "For Windows, please use WSL or refer to manual installation"
fi

echo "Detected OS: $OS"
echo ""

# Install system dependencies
echo "Step 1: Installing system dependencies..."
if [[ "$OS" == "Linux" ]]; then
    sudo apt-get update
    sudo apt-get install -y \
        build-essential \
        cmake \
        libsdl2-dev \
        libpng-dev \
        libedit-dev \
        libzip-dev \
        qtbase5-dev \
        libqt5opengl5-dev \
        python3-dev \
        git
elif [[ "$OS" == "macOS" ]]; then
    # Install Homebrew if not present
    if ! command -v brew &> /dev/null; then
        echo "Installing Homebrew..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    fi
    
    brew install cmake sdl2 libpng qt5 python3
fi

# Clone and build mGBA
echo ""
echo "Step 2: Building mGBA with Python bindings..."
cd /tmp

if [ -d "mgba" ]; then
    echo "Removing existing mGBA directory..."
    rm -rf mgba
fi

git clone https://github.com/mgba-emu/mgba.git
cd mgba

mkdir build && cd build

# CRITICAL: Enable Python bindings
echo "Configuring with Python bindings enabled..."
cmake -DBUILD_PYTHON=ON -DBUILD_QT=ON ..

echo "Building mGBA (this may take a few minutes)..."
make -j$(nproc)

echo "Installing mGBA..."
sudo make install

# Install Python dependencies
echo ""
echo "Step 3: Installing Python dependencies..."
cd ~/pokemon_rl_project

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install pygba after mGBA is built
pip install pygba

# Install other dependencies
pip install -r requirements.txt

echo ""
echo "=== Setup Complete! ==="
echo ""
echo "To start training:"
echo "1. Activate the virtual environment: source venv/bin/activate"
echo "2. Place your Pokémon ROM in the project directory"
echo "3. Run: python main.py --rom your_rom.gba"
echo ""
echo "Note: You need a legal Pokémon FireRed/LeafGreen ROM file."
