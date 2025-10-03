from human_mouse import WebcamMouseController, GAMING_CONFIG, PRECISION_CONFIG, CASUAL_CONFIG

if __name__ == "__main__":
    # Choose configuration preset
    print("🚀 Advanced Webcam Mouse Controller 2025")
    print("Choose your configuration:")
    print("1. 🎮 Gaming Mode (High FPS, responsive)")
    print("2. 🎯 Precision Mode (Smooth, accurate)")
    print("3. ☕ Casual Mode (Balanced)")
    print("4. ⚙️  Custom Configuration")

    choice = input("Enter choice (1-4): ").strip()

    if choice == "1":
        config = GAMING_CONFIG
        print("🎮 Gaming Mode selected - Ultra responsive!")
    elif choice == "2":
        config = PRECISION_CONFIG
        print("🎯 Precision Mode selected - Smooth and accurate!")
    elif choice == "3":
        config = CASUAL_CONFIG
        print("☕ Casual Mode selected - Balanced performance!")
    else:
        config = None  # Use default
        print("⚙️ Using default configuration")

    # Initialize and run the advanced controller
    controller = WebcamMouseController(config)
    controller.run()
