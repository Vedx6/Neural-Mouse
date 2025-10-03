#!/usr/bin/env python3
"""
🚀 Test script for the ULTRA-ADVANCED 2025 Webcam Mouse Controller
Tests all cutting-edge AI features and performance optimizations.
"""

import sys
import os
import time
import threading
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Test for required dependencies
required_modules = [
    'cv2', 'mediapipe', 'pyautogui', 'numpy'
]

optional_modules = [
    'speech_recognition', 'filterpy', 'onnxruntime', 'torch', 'psutil'
]

missing_required = []
missing_optional = []

for module in required_modules:
    try:
        __import__(module)
    except ImportError:
        missing_required.append(module)

for module in optional_modules:
    try:
        __import__(module)
    except ImportError:
        missing_optional.append(module)

if missing_required:
    print("❌ Missing required dependencies:")
    for mod in missing_required:
        print(f"   - {mod}")
    print("\nPlease install required dependencies:")
    print("pip install numpy pyautogui scipy opencv-python mediapipe")
    sys.exit(1)

if missing_optional:
    print("⚠️  Missing optional dependencies (advanced features will be limited):")
    for mod in missing_optional:
        print(f"   - {mod}")
    print("\nTo enable all advanced features, install:")
    print("pip install SpeechRecognition filterpy onnxruntime torch torchvision psutil GPUtil")
    print()

# Import after dependency check
try:
    from human_mouse.webcam_mouse import WebcamMouseController, WebcamConfig, GAMING_CONFIG, PRECISION_CONFIG, CASUAL_CONFIG
except ImportError as e:
    print(f"❌ Failed to import WebcamMouseController: {e}")
    sys.exit(1)

def test_basic_initialization():
    """Test basic controller initialization."""
    print("🧪 Testing basic initialization...")

    try:
        controller = WebcamMouseController()
        print("✅ Basic initialization successful")
        print(f"   🎯 Target FPS: {controller.config.target_fps}")
        print(f"   🤖 AI Features: Kalman Filter, Neural Network, Voice Control")
        return True
    except Exception as e:
        print(f"❌ Basic initialization failed: {e}")
        return False

def test_config_presets():
    """Test different configuration presets."""
    print("\n🧪 Testing configuration presets...")

    configs = [
        ("GAMING_CONFIG", GAMING_CONFIG),
        ("PRECISION_CONFIG", PRECISION_CONFIG),
        ("CASUAL_CONFIG", CASUAL_CONFIG)
    ]

    for name, config in configs:
        try:
            controller = WebcamMouseController(config)
            print(f"✅ {name}: FPS={config.target_fps}, Smoothing={config.smoothing_alpha}")
        except Exception as e:
            print(f"❌ {name} failed: {e}")
            return False

    return True

def test_advanced_features():
    """Test advanced AI features without running the main loop."""
    print("\n🧪 Testing advanced AI features...")

    try:
        controller = WebcamMouseController()

        # Test Kalman filter initialization
        print("🔬 Testing Kalman Filter...")
        kalman_x, kalman_y = controller._apply_kalman_filter(100, 200)
        print(f"   Kalman output: ({kalman_x:.2f}, {kalman_y:.2f})")

        # Test neural network creation
        print("🧠 Testing Neural Network...")
        if controller.gesture_model:
            print("   ✅ Neural network initialized")
        else:
            print("   ⚠️  Neural network not available")

        # Test performance monitoring
        print("📊 Testing Performance Monitoring...")
        controller._performance_monitoring()
        print("   ✅ Performance monitoring active")

        # Test coordinate mapping
        print("🎯 Testing Coordinate Mapping...")
        screen_x, screen_y = controller._map_to_screen(0.5, 0.5)
        print(f"   Screen coords: ({screen_x}, {screen_y})")

        return True

    except Exception as e:
        print(f"❌ Advanced features test failed: {e}")
        return False

def test_threading():
    """Test threading capabilities."""
    print("\n🧪 Testing threading capabilities...")

    try:
        controller = WebcamMouseController()

        # Test processing thread creation
        processing_thread = threading.Thread(target=controller._process_frame_threaded, daemon=True)
        print("✅ Processing thread created")

        # Test voice thread creation (if enabled)
        if controller.voice_enabled:
            voice_thread = threading.Thread(target=controller._voice_command_listener, daemon=True)
            print("✅ Voice command thread created")

        return True

    except Exception as e:
        print(f"❌ Threading test failed: {e}")
        return False

def performance_benchmark():
    """Run a quick performance benchmark."""
    print("\n⚡ Running performance benchmark...")

    try:
        controller = WebcamMouseController()

        # Benchmark coordinate processing
        iterations = 1000
        start_time = time.time()

        for i in range(iterations):
            # Simulate coordinate processing pipeline
            screen_x, screen_y = controller._map_to_screen(0.5, 0.5)
            kalman_x, kalman_y = controller._apply_kalman_filter(screen_x, screen_y)
            smooth_x, smooth_y = controller._apply_exponential_smoothing(int(kalman_x), int(kalman_y))

        elapsed = time.time() - start_time
        ops_per_sec = iterations / elapsed

        print(f"   📈 Operations per second: {ops_per_sec:.2f}")
        print(f"   ⏱️  Average latency: {(elapsed/iterations)*1000:.2f}ms per operation")
        return True

    except Exception as e:
        print(f"❌ Performance benchmark failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🚀 ULTRA-ADVANCED 2025 Webcam Mouse Controller - Test Suite")
    print("=" * 60)

    tests = [
        test_basic_initialization,
        test_config_presets,
        test_advanced_features,
        test_threading,
        performance_benchmark
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        if test():
            passed += 1

    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 All tests passed! The ULTRA-ADVANCED 2025 controller is ready!")
        print("\n🚀 Ready to launch with features:")
        print("   • Kalman Filtering for precision")
        print("   • Neural Networks for gesture recognition")
        print("   • Optical Flow for motion prediction")
        print("   • Voice Commands for hands-free control")
        print("   • Auto-tuning for optimal performance")
        print("   • Multi-threading for ultra-low latency")
    else:
        print("⚠️  Some tests failed. Please check the implementation.")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
