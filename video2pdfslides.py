import hashlib
import os
import re
import stat
import time
import cv2
import imutils
import shutil
import img2pdf
import glob
import argparse
from pathlib import Path

############# Define constants

OUTPUT_SLIDES_DIR = Path("output")
# Keep folder/PDF names short enough for OneDrive/Windows MAX_PATH limits.
MAX_OUTPUT_NAME_LEN = 60


def video_stem(video_path):
    """Return the video filename without extension (Windows-safe)."""
    # Normalize separators so paths like .\\input\\file.mp4 work on all OSes.
    return Path(str(video_path).replace("\\", "/")).stem


def sanitize_output_name(stem):
    """Make a short, filesystem-safe output name from a video stem."""
    raw = str(stem).strip()
    name = raw
    # Normalize common unicode dashes/spaces that break OpenCV/Windows paths.
    name = name.replace("–", "-").replace("—", "-").replace("−", "-")
    name = name.replace("\u00a0", " ")
    # Remove characters that are invalid or awkward in Windows paths.
    name = re.sub(r'[<>:"/\\|?*#]+', "", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    changed = name != raw
    if not name:
        name = "video"
        changed = True

    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    max_base = max(8, MAX_OUTPUT_NAME_LEN - 9)  # room for "_" + 8-char hash
    if len(name) > max_base:
        name = name[:max_base].rstrip(" .-_")
        return f"{name}_{digest}"
    if changed:
        return f"{name}_{digest}"
    return name


def save_image(path, image):
    """
    Save an image with Unicode-safe I/O.

    cv2.imwrite() often fails silently on Windows with non-ASCII / special paths.
    Encoding first and writing bytes via pathlib avoids that.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise IOError(f"failed to encode PNG for {path}")
    path.write_bytes(buffer.tobytes())
    if not path.is_file() or path.stat().st_size == 0:
        raise IOError(f"failed to write PNG to {path}")
    return str(path)

FRAME_RATE = 3                   # no.of frames per second that needs to be processed, fewer the count faster the speed
WARMUP = FRAME_RATE              # initial number of frames to be skipped
FGBG_HISTORY = FRAME_RATE * 15   # no.of frames in background object
VAR_THRESHOLD = 16               # Threshold on the squared Mahalanobis distance between the pixel and the model to decide whether a pixel is well described by the background model.
DETECT_SHADOWS = False            # If true, the algorithm will detect shadows and mark them.
MIN_PERCENT = 0.1                # min % of diff between foreground and background to detect if motion has stopped
MAX_PERCENT = 3                  # max % of diff between foreground and background to detect if frame is still in motion
# Mean absolute pixel difference (0-255) vs last saved slide. Lower = stricter uniqueness.
DUPLICATE_DIFF_THRESHOLD = 3.0
COMPARE_SIZE = (64, 64)


def frame_fingerprint(frame):
    """Compact grayscale fingerprint for near-duplicate comparison."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.resize(gray, COMPARE_SIZE, interpolation=cv2.INTER_AREA)


def mean_abs_diff(fingerprint_a, fingerprint_b):
    """Average absolute difference between two fingerprints (0 identical, up to 255)."""
    return float(cv2.absdiff(fingerprint_a, fingerprint_b).mean())


def is_duplicate_of_last(fingerprint, last_fingerprint, threshold):
    if last_fingerprint is None:
        return False, None
    diff = mean_abs_diff(fingerprint, last_fingerprint)
    return diff < threshold, diff


def get_frames(video_path):
    '''A fucntion to return the frames from a video located at video_path
    this function skips frames as defined in FRAME_RATE'''
    
    
    # open a pointer to the video file initialize the width and height of the frame
    vs = cv2.VideoCapture(video_path)
    if not vs.isOpened():
        raise Exception(f'unable to open file {video_path}')


    total_frames = vs.get(cv2.CAP_PROP_FRAME_COUNT)
    frame_time = 0
    frame_count = 0
    print("total_frames: ", total_frames)
    print("FRAME_RATE", FRAME_RATE)

    # loop over the frames of the video
    while True:
        # grab a frame from the video

        vs.set(cv2.CAP_PROP_POS_MSEC, frame_time * 1000)    # move frame to a timestamp
        frame_time += 1/FRAME_RATE

        (_, frame) = vs.read()
        # if the frame is None, then we have reached the end of the video file
        if frame is None:
            break

        frame_count += 1
        yield frame_count, frame_time, frame

    vs.release()
 


def detect_unique_screenshots(video_path, output_folder_screenshot_path, diff_threshold=DUPLICATE_DIFF_THRESHOLD):
    ''''''
    # Initialize fgbg a Background object with Parameters
    # history = The number of frames history that effects the background subtractor
    # varThreshold = Threshold on the squared Mahalanobis distance between the pixel and the model to decide whether a pixel is well described by the background model. This parameter does not affect the background update.
    # detectShadows = If true, the algorithm will detect shadows and mark them. It decreases the speed a bit, so if you do not need this feature, set the parameter to false.

    fgbg = cv2.createBackgroundSubtractorMOG2(history=FGBG_HISTORY, varThreshold=VAR_THRESHOLD,detectShadows=DETECT_SHADOWS)

    
    captured = False
    start_time = time.time()
    (W, H) = (None, None)

    screenshoots_count = 0
    skipped_duplicates = 0
    last_fingerprint = None
    print(f'duplicate diff threshold: {diff_threshold}')

    for frame_count, frame_time, frame in get_frames(video_path):
        orig = frame.copy() # clone the original frame (so we can save it later), 
        frame = imutils.resize(frame, width=600) # resize the frame
        mask = fgbg.apply(frame) # apply the background subtractor

        # apply a series of erosions and dilations to eliminate noise
#            eroded_mask = cv2.erode(mask, None, iterations=2)
#            mask = cv2.dilate(mask, None, iterations=2)

        # if the width and height are empty, grab the spatial dimensions
        if W is None or H is None:
            (H, W) = mask.shape[:2]

        # compute the percentage of the mask that is "foreground"
        p_diff = (cv2.countNonZero(mask) / float(W * H)) * 100

        # if p_diff less than N% then motion has stopped, thus capture the frame

        if p_diff < MIN_PERCENT and not captured and frame_count > WARMUP:
            captured = True
            fingerprint = frame_fingerprint(orig)
            is_duplicate, diff = is_duplicate_of_last(fingerprint, last_fingerprint, diff_threshold)
            if is_duplicate:
                skipped_duplicates += 1
                print(
                    f"skipping near-duplicate at {round(frame_time/60, 2)} min "
                    f"(diff={diff:.2f} < {diff_threshold})"
                )
                continue

            filename = f"{screenshoots_count:03}_{round(frame_time/60, 2)}.png"

            path = Path(output_folder_screenshot_path) / filename
            if diff is not None:
                print(f"saving {path} (diff={diff:.2f})")
            else:
                print(f"saving {path}")
            save_image(path, orig)
            last_fingerprint = fingerprint
            screenshoots_count += 1

        # otherwise, either the scene is changing or we're still in warmup
        # mode so let's wait until the scene has settled or we're finished
        # building the background model
        elif captured and p_diff >= MAX_PERCENT:
            captured = False
    print(f'{screenshoots_count} screenshots Captured!')
    print(f'{skipped_duplicates} near-duplicate candidates skipped')
    print(f'Time taken {time.time()-start_time}s')
    if screenshoots_count == 0:
        raise RuntimeError(
            "no screenshots were saved; try lowering --diff-threshold "
            "or adjusting MIN_PERCENT/MAX_PERCENT"
        )
    return screenshoots_count


def _clear_readonly_and_retry(func, path, exc_info=None):
    """shutil.rmtree callback: clear read-only bit and retry (common on Windows)."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def _rmtree_best_effort(path):
    """Remove a directory tree; tolerate Windows/OneDrive locks where possible."""
    path = Path(path)
    if not path.exists():
        return True

    try:
        shutil.rmtree(path, onexc=_clear_readonly_and_retry)
    except TypeError:
        # Python < 3.12 uses onerror instead of onexc
        shutil.rmtree(path, onerror=lambda f, p, e: _clear_readonly_and_retry(f, p, e))
    except OSError:
        pass

    if not path.exists():
        return True

    # Fallback: delete children individually, then the folder.
    for child in list(path.iterdir()):
        try:
            if child.is_dir():
                _rmtree_best_effort(child)
            else:
                os.chmod(child, stat.S_IWRITE)
                child.unlink()
        except OSError as err:
            print(f'warning: could not remove {child}: {err}')

    try:
        os.chmod(path, stat.S_IWRITE)
        path.rmdir()
    except OSError:
        pass

    return not path.exists()


def initialize_output_folder(video_path):
    '''Clean the per-video output folder if already exists'''
    stem = video_stem(video_path)
    if not stem:
        raise ValueError(f'unable to derive output name from video path: {video_path}')

    output_name = sanitize_output_name(stem)
    OUTPUT_SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    output_folder_screenshot_path = (OUTPUT_SLIDES_DIR / output_name).resolve()

    # Never delete the top-level output directory itself.
    if output_folder_screenshot_path == OUTPUT_SLIDES_DIR.resolve():
        raise ValueError(f'refusing to delete top-level output directory for path: {video_path}')

    if stem != output_name:
        print(f'using shortened output name: {output_name}')

    if output_folder_screenshot_path.exists():
        removed = _rmtree_best_effort(output_folder_screenshot_path)
        if not removed:
            # OneDrive/Explorer may keep the folder locked; reuse if empty,
            # otherwise fall back to a unique sibling directory.
            remaining = list(output_folder_screenshot_path.iterdir())
            if remaining:
                alt = OUTPUT_SLIDES_DIR / f"{output_name}_{int(time.time())}"
                alt.mkdir(parents=True, exist_ok=True)
                print(
                    f'warning: could not clear locked folder '
                    f'{output_folder_screenshot_path}; using {alt}'
                )
                output_folder_screenshot_path = alt.resolve()
            else:
                print(
                    f'warning: could not recreate '
                    f'{output_folder_screenshot_path}; reusing existing folder'
                )

    output_folder_screenshot_path.mkdir(parents=True, exist_ok=True)
    print('initialized output folder', output_folder_screenshot_path)
    return str(output_folder_screenshot_path), output_name


def convert_screenshots_to_pdf(output_name, output_folder_screenshot_path):
    OUTPUT_SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    output_pdf_path = (OUTPUT_SLIDES_DIR / f"{output_name}.pdf").resolve()
    print('output_folder_screenshot_path', output_folder_screenshot_path)
    print('output_pdf_path', output_pdf_path)
    print('converting images to pdf..')
    png_files = sorted(glob.glob(os.path.join(output_folder_screenshot_path, "*.png")))
    if not png_files:
        raise FileNotFoundError(
            f'no PNG screenshots found in {output_folder_screenshot_path}. '
            'OpenCV may have failed to write files (long/special path).'
        )
    with open(output_pdf_path, "wb") as f:
        f.write(img2pdf.convert(png_files))
    print('Pdf Created!')
    print('pdf saved at', output_pdf_path)


if __name__ == "__main__":
    
#     video_path = "./input/Test Video 2.mp4"
#     choice = 'y'
#     output_folder_screenshot_path = initialize_output_folder(video_path)
    
    
    parser = argparse.ArgumentParser(
        description="Convert a presentation video into unique PDF slides"
    )
    parser.add_argument("video_path", help="path of video to be converted to pdf slides", type=str)
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=DUPLICATE_DIFF_THRESHOLD,
        help=(
            "mean absolute pixel difference vs last saved slide; "
            f"lower is stricter (default: {DUPLICATE_DIFF_THRESHOLD})"
        ),
    )
    args = parser.parse_args()
    video_path = args.video_path

    print('video_path', video_path)
    output_folder_screenshot_path, output_name = initialize_output_folder(video_path)
    detect_unique_screenshots(
        video_path,
        output_folder_screenshot_path,
        diff_threshold=args.diff_threshold,
    )

    print('Please Manually verify screenshots and delete duplicates')
    while True:
        choice = input("Press y to continue and n to terminate")
        choice = choice.lower().strip()
        if choice in ['y', 'n']:
            break
        else:
            print('please enter a valid choice')

    if choice == 'y':
        convert_screenshots_to_pdf(output_name, output_folder_screenshot_path)