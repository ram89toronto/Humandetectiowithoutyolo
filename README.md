# Human Detection Streamlit App

A modern, real-time human detection application built with Streamlit and the latest RFDETR model.

## 🚀 Features

- 🔍 **Real-time human detection** via webcam
- 📊 **Interactive metrics** with confidence scores
- 🎯 **Focused detection** - filters for humans only
- 📱 **Modern web interface** with responsive design
- ⚡ **Optimized performance** with cached model loading
- 🛡️ **Robust error handling** for better user experience

## 📦 Installation

### ⚠️ IMPORTANT: Always Create a New Environment

**Never install directly in your base environment!** This prevents dependency conflicts and ensures a clean setup.

### Option 1: Using Conda (Recommended)

```bash
# Create a new conda environment
conda create -n human-detection python=3.9

# Activate the environment
conda activate human-detection

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Using Python venv

```bash
# Create a new virtual environment
python -m venv human-detection-env

# Activate the environment
# On Windows:
human-detection-env\Scripts\activate
# On macOS/Linux:
source human-detection-env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Using pipenv

```bash
# Install pipenv if you don't have it
pip install pipenv

# Create and activate environment
pipenv install
pipenv shell
```

## 🎮 Running the Application

1. **Ensure your environment is activated**:
```bash
# For conda:
conda activate human-detection

# For venv:
source human-detection-env/bin/activate  # macOS/Linux
# or
human-detection-env\Scripts\activate     # Windows
```

2. **Run the Streamlit app**:
```bash
streamlit run app.py
```

3. **Open your browser** to the URL shown (typically `http://localhost:8501`)

## 🛠️ Environment Management

### Checking Your Environment

```bash
# Verify you're in the correct environment
conda info --envs  # for conda
# or
which python       # for venv (should show your env path)
```

### Deactivating the Environment

```bash
# When you're done
conda deactivate   # for conda
# or
deactivate         # for venv
```

### Removing the Environment (if needed)

```bash
# For conda:
conda env remove -n human-detection

# For venv:
rm -rf human-detection-env  # macOS/Linux
# or
rmdir /s human-detection-env  # Windows
```

## 📊 Detection Details

- **Target Class**: Human (COCO class ID: 0)
- **Model**: RFDETR Base for state-of-the-art performance
- **Annotation**: Bounding boxes with confidence labels
- **Filtering**: Automatic filtering for human detections only

## 🛠️ System Requirements

- **Python**: 3.8 or higher (3.9 recommended)
- **RAM**: Minimum 4GB (8GB recommended)
- **Camera**: Webcam access required
- **OS**: Windows, macOS, or Linux
- **Package Manager**: conda, pip, or pipenv

## 🔍 Troubleshooting

### Environment Issues:

1. **"Command not found" errors**:
   - Ensure environment is activated
   - Check if packages are installed: `pip list`

2. **Import errors**:
   - Reinstall in fresh environment
   - Check Python version compatibility

3. **Permission errors**:
   - Use `--user` flag if needed: `pip install --user -r requirements.txt`
   - Check directory permissions

### Common Issues:

1. **Camera not working**:
   - Check browser permissions
   - Ensure camera is not in use by other applications

2. **Model loading fails**:
   - Check internet connection (for model download)
   - Ensure sufficient RAM available
   - Verify environment is activated

3. **Slow performance**:
   - Reduce image resolution
   - Close other applications
   - Use higher confidence threshold

##  Important Notes

- **Always activate your environment** before running the app
- **Never install in base environment** - this can break other projects
- **Use the exact Python version** specified in requirements
- **Keep environment isolated** from other projects

## Performance Tips

- **Higher confidence threshold** = faster processing, fewer false positives
- **Good lighting** improves detection accuracy
- **Clear camera view** of subjects enhances results
- **Fresh environment** ensures optimal performance

## Contributing

1. Create a new environment for development
2. Install development dependencies
3. Follow the same environment practices

## 📄 License

This project is open source and available under the MIT License. 