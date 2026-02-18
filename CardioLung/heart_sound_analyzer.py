"""
Interactive Heart Sound Analyzer
Command-line tool for classifying heart sounds using the trained EfficientNetV2 model.
"""

import sys
import os
from pathlib import Path
import argparse
from heart_classifier import HeartSoundClassifier


def analyze_single_file(classifier, audio_path):
    """Analyze a single heart sound file."""
    if not os.path.exists(audio_path):
        print(f"❌ File not found: {audio_path}")
        return None
    
    result = classifier.predict(audio_path, show_viz=True)
    return result


def analyze_directory(classifier, directory_path, pattern="*.wav"):
    """Analyze all audio files in a directory."""
    audio_files = list(Path(directory_path).glob(pattern))
    
    if not audio_files:
        print(f"❌ No {pattern} files found in {directory_path}")
        return []
    
    print(f"\n📂 Found {len(audio_files)} audio files")
    results = classifier.predict_batch(audio_files)
    
    # Summary table
    print(f"\n{'='*80}")
    print(f"{'Filename':<30} {'Predicted Class':<15} {'Confidence':<12}")
    print(f"{'='*80}")
    for audio_file, result in zip(audio_files, results):
        print(f"{audio_file.name:<30} {result['predicted_class']:<15} {result['confidence']:>6.2f}%")
    print(f"{'='*80}")
    
    return results


def interactive_mode(classifier):
    """Interactive command-line interface."""
    print("\n" + "="*60)
    print("INTERACTIVE HEART SOUND ANALYZER")
    print("="*60)
    print("\nCommands:")
    print("  1. Analyze single file: enter file path")
    print("  2. Analyze directory: enter 'dir <path>'")
    print("  3. Show classes: enter 'classes'")
    print("  4. Exit: enter 'quit' or 'exit'")
    print("="*60)
    
    while True:
        user_input = input("\n> ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if user_input.lower() == 'classes':
            print("\n" + "="*60)
            print("HEART SOUND CLASSES")
            print("="*60)
            for cls, desc in classifier.get_class_descriptions().items():
                print(f"\n{cls.upper()}")
                print(f"  {desc}")
            continue
        
        if user_input.lower().startswith('dir '):
            directory = user_input[4:].strip()
            analyze_directory(classifier, directory)
            continue
        
        # Assume it's a file path
        analyze_single_file(classifier, user_input)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze heart sound recordings using trained EfficientNetV2 model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze single file
  python heart_sound_analyzer.py heart_recording.wav
  
  # Analyze all WAV files in directory
  python heart_sound_analyzer.py --dir ./heart_sounds/
  
  # Interactive mode
  python heart_sound_analyzer.py --interactive
  
  # Use custom model
  python heart_sound_analyzer.py recording.wav --model custom_model.keras
        """
    )
    
    parser.add_argument('audio_file', nargs='?', help='Path to audio file to analyze')
    parser.add_argument('--dir', '--directory', dest='directory', 
                       help='Analyze all audio files in directory')
    parser.add_argument('--model', default='models/heart_specialist_efficientnetv2_improved.keras',
                       help='Path to model file (default: models/heart_specialist_efficientnetv2_improved.keras)')
    parser.add_argument('--encoder', default='models/heart_label_encoder.joblib',
                       help='Path to label encoder (default: models/heart_label_encoder.joblib)')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--no-viz', action='store_true',
                       help='Disable visualization')
    
    args = parser.parse_args()
    
    # Initialize classifier
    try:
        classifier = HeartSoundClassifier(args.model, args.encoder)
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return 1
    
    # Interactive mode
    if args.interactive:
        interactive_mode(classifier)
        return 0
    
    # Directory mode
    if args.directory:
        analyze_directory(classifier, args.directory)
        return 0
    
    # Single file mode
    if args.audio_file:
        result = analyze_single_file(classifier, args.audio_file)
        return 0 if result else 1
    
    # No arguments - show help
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
