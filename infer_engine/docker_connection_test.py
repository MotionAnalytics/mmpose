import os
from pathlib import Path
import cv2
import argparse
import sys


def verify_video_file(video_path: Path) -> bool:
    print("\n4. Verifying requested video file:")
    print(f"   Path: {video_path} (absolute={video_path.is_absolute()})")

    if not video_path.exists():
        print(f"   ❌ File not found at: {video_path}")

        # Helpful fallback: try by name under '/inputs'
        alt = Path("/inputs") / video_path.name
        if alt.exists():
            print(f"   ℹ️ Found by name at: {alt}")
            video_path = alt
        else:
            # Show what's inside '/inputs' to help debug mounts
            inputs_dir = Path("/inputs")
            if inputs_dir.exists():
                children = [p.name for p in inputs_dir.glob("*")]
                print(f"   Contents of '/inputs': {children}")
            return False

    if not video_path.is_file():
        print(f"   ❌ Not a regular file: {video_path}")
        return False

    size = video_path.stat().st_size
    print(f"   ✅ Exists. Size: {size} bytes")
    print(f"   Readable: {os.access(video_path, os.R_OK)}")

    # Optional: try opening with OpenCV if available
    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print("   ❌ OpenCV could not open the file")
            return False
        ok, _ = cap.read()
        cap.release()
        if not ok:
            print("   ❌ OpenCV could not read the first frame")
            return False
        print("   ✅ OpenCV can open and read the first frame")
    else:
        print("   ℹ️ OpenCV not available, skipped decode test")

    return True


def test_mountings():
    """Test that all expected directories are mounted correctly."""

    print("=" * 60)
    print("🔍 Testing Docker Volume Mountings")
    print("=" * 60)

    # Test 1: Code directory
    print("\n1. Testing /opt/project mount (code):")
    project_dir = Path("/opt/project")
    if project_dir.exists():
        print(f"   ✅ {project_dir} exists")
        print(f"   Contents: {list(project_dir.iterdir())[:5]}")  # Show first 5 items
    else:
        print(f"   ❌ {project_dir} NOT FOUND")

    # Test 2: Input directory
    print("\n2. Testing /inputs mount:")
    inputs_dir = Path("/inputs")
    if inputs_dir.exists():
        print(f"   ✅ {inputs_dir} exists")
        files = list(inputs_dir.glob("*"))
        print(f"   Found {len(files)} items")
        for f in files:
            print(f"      - {f.name} ({f.stat().st_size / 1024:.2f} KB)")
    else:
        print(f"   ❌ {inputs_dir} NOT FOUND")

    # Test 3: Output directory
    print("\n3. Testing /outputs mount:")
    outputs_dir = Path("/outputs")
    if outputs_dir.exists():
        print(f"   ✅ {outputs_dir} exists")
        print(f"   Writable: {os.access(outputs_dir, os.W_OK)}")

        # Try creating a test file
        test_file = outputs_dir / "mount_test.txt"
        try:
            test_file.write_text("Mount test successful!")
            print(f"   ✅ Successfully wrote test file: {test_file}")
            test_file.unlink()  # Clean up
        except Exception as e:
            print(f"   ❌ Failed to write test file: {e}")
    else:
        print(f"   ❌ {outputs_dir} NOT FOUND")

    print("\n" + "=" * 60)
    print("✅ Mount testing complete!")
    print("=" * 60)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=""
                    , help="Container path for input video")
    ap.add_argument("--outdir", default="/outputs", help="Container path for outputs")
    args = ap.parse_args()
    # Run your existing mount checks
    test_mountings()
    # Verify the requested file
    video_ok = verify_video_file(Path(args.video))

    # Ensure CI/host sees failure if the file is missing/unreadable
    if not video_ok:
        sys.exit(2)