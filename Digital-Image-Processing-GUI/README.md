# Digital Image Processing: Denoising & Morphological Segmentation (GUI)

A desktop application (Python + Tkinter) that loads an image, corrupts it with **salt & pepper noise**, removes the noise with a **median filter**, and then segments the objects using **morphological operations** and the **watershed algorithm**. All **8 processing stages** are shown side by side in a scrollable gallery and saved as PNG files.

![Application results gallery](docs/screenshot_2_stages_1-2.png)

*The application running on Windows 11: the original image and the salt & pepper noise stage.*

---

## Table of Contents

1. [Features](#features)
2. [Screenshots](#screenshots)
3. [The Processing Pipeline](#the-processing-pipeline)
4. [Libraries Used](#libraries-used)
5. [Project Structure](#project-structure)
6. [Code Overview](#code-overview)
7. [Installation](#installation)
8. [How to Run](#how-to-run)
9. [How to Use the Application](#how-to-use-the-application)
10. [Output Files](#output-files)
11. [Tunable Parameters](#tunable-parameters)
12. [Notes and Limitations](#notes-and-limitations)

---

## Features

- Load an image (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`).
- Add random salt & pepper noise (2.5% of the pixels by default).
- Remove the noise with a 5x5 median filter.
- Build a binary foreground mask automatically (Gaussian blur + Otsu threshold).
- Apply erosion, dilation, opening and closing.
- Segment the objects with the watershed algorithm; region borders are drawn in red.
- View all 8 stages in a scrollable gallery and save them to the `outputs/` folder.
- The processing runs in a **background thread**, so the window never freezes.
- Custom-drawn interface (buttons, icons and the animated pastel background are all generated in code with Pillow).

---

## Screenshots

**1. Start screen** (before loading an image)

![Start screen](docs/screenshot_1_start.png)

**2. Stages 01 and 02:** the original image and the image after adding salt & pepper noise

![Stages 1 and 2](docs/screenshot_2_stages_1-2.png)

**3. Stages 03 and 04:** the median filter removes the noise; erosion of the binary mask

![Stages 3 and 4](docs/screenshot_3_stages_3-4.png)

**4. Stages 05 and 06:** dilation and opening

![Stages 5 and 6](docs/screenshot_4_stages_5-6.png)

**5. Stages 07 and 08:** closing and the watershed segmentation (region borders in red)

![Stages 7 and 8](docs/screenshot_5_stages_7-8.png)

**6. The `outputs` folder** with the 8 saved PNG files

![Outputs folder](docs/screenshot_6_outputs_folder.png)

---

## The Processing Pipeline

| # | Stage | Function | OpenCV call | What it does |
|---|-------|----------|-------------|--------------|
| 01 | Original image | `choose_image` | `cv2.imdecode` | The image selected by the user |
| 02 | Salt & pepper noise | `add_salt_pepper` | NumPy random indexing | Sets 2.5% of the pixels to black or white (half each) |
| 03 | Median filter | `apply_median` | `cv2.medianBlur` (5x5) | Replaces each pixel with the median of its neighbourhood; removes the impulse noise and keeps edges |
| - | Foreground mask | `make_foreground_mask` | `cvtColor`, `GaussianBlur`, `threshold` (Otsu), `morphologyEx` | Converts the denoised image to a clean black and white mask (objects are white) |
| 04 | Erosion | `apply_erosion` | `cv2.erode` (3x3, 1 iteration) | Shrinks the white objects and removes tiny specks |
| 05 | Dilation | `apply_dilation` | `cv2.dilate` (3x3, 1 iteration) | Grows the white objects |
| 06 | Opening | `apply_opening` | `cv2.morphologyEx` `MORPH_OPEN` (3x3, 2 iterations) | Erosion followed by dilation; removes small white noise |
| 07 | Closing | `apply_closing` | `cv2.morphologyEx` `MORPH_CLOSE` (3x3, 2 iterations) | Dilation followed by erosion, applied on the opening result; fills small holes |
| 08 | Watershed segmentation | `apply_watershed` | `distanceTransform`, `connectedComponents`, `cv2.watershed` | Draws the region boundaries in red on the original image |

### How the stages are connected

```
original --> add_salt_pepper --> noisy --> apply_median --> denoised --> make_foreground_mask --> binary
binary --> apply_erosion   --> erosion
binary --> apply_dilation  --> dilation
binary --> apply_opening   --> opening --> apply_closing --> closing
original + closing --> apply_watershed --> watershed result
```

### How the foreground mask is built (`make_foreground_mask`)

1. Convert the image to grayscale (OpenCV stores colours as BGR).
2. Smooth it with a 5x5 Gaussian blur.
3. Compute two Otsu thresholds: normal and inverted. Otsu chooses the threshold value automatically.
4. Look at the pixels on the **border** of the image. If more than half of them are white in the inverted mask, use the normal mask instead. This makes the function work whether the objects are brighter or darker than the background.
5. Clean the mask with one opening and two closings (3x3).

### How the watershed stage works (`apply_watershed`)

1. **Sure background**: dilate the closing result 3 times.
2. **Sure foreground**: compute the distance transform of the mask and keep the pixels farther than `0.38 * max distance` from the background.
3. **Unknown region**: sure background minus sure foreground.
4. Label the sure-foreground components as markers, mark the unknown region as 0, and run `cv2.watershed` on the original image.
5. Pixels where the algorithm finds a boundary are painted red. If no foreground is found, the outer contours of the mask are drawn instead.

---

## Libraries Used

| Library | Purpose in this project | Install |
|---------|-------------------------|---------|
| **OpenCV** (`opencv-python`, imported as `cv2`) | Image reading and writing, median filter, thresholding, morphology, distance transform, watershed | `pip` |
| **NumPy** | Image arrays, random noise generation, array maths | `pip` |
| **Pillow** (`PIL`) | Drawing the whole interface: text, rounded shapes, gradients, blur, compositing | `pip` |
| **Tkinter** | The window, canvas, file dialog and message boxes | Included with Python (see the note below) |
| Standard library | `os`, `sys`, `time`, `queue`, `threading`, `subprocess` (paths, timing, background processing and opening the output folder) | Included with Python |

> **Tkinter on Linux:** if you get `ModuleNotFoundError: No module named 'tkinter'`, install it with `sudo apt install python3-tk`. On Windows and macOS it is included in the official Python installer.

---

## Project Structure

```
Digital-Image-Processing-GUI/
|-- project_digital_final.py   # the whole application
|-- requirements.txt           # Python dependencies
|-- README.md                  # this file
|-- .gitignore
|-- docs/                      # screenshots used in this README
|   |-- screenshot_1_start.png
|   |-- screenshot_2_stages_1-2.png
|   |-- screenshot_3_stages_3-4.png
|   |-- screenshot_4_stages_5-6.png
|   |-- screenshot_5_stages_7-8.png
|   `-- screenshot_6_outputs_folder.png
`-- outputs/                   # created automatically when you run the pipeline
```

---

## Code Overview

Everything is in `project_digital_final.py`. The file is organised as follows:

| Part | Names | Role |
|------|-------|------|
| Settings | `APP_TITLE`, `OUTPUT_DIR`, colour constants, `hx` | Window title, output folder and the pastel colour palette |
| Image processing | `add_salt_pepper`, `apply_median`, `make_foreground_mask`, `apply_erosion`, `apply_dilation`, `apply_opening`, `apply_closing`, `apply_watershed` | One function per pipeline stage |
| Pipeline | `run_pipeline`, `save_results` | Runs all stages in order, builds the 8 results and saves them as PNG files |
| Drawing helpers | `get_font`, `draw_text`, `rounded_sprite`, `gradient_img`, `cube_sprite`, `draw_icon`, `button_sprite`, `split_rgba`, `to_pil` | Create the buttons, icons and shapes as Pillow images |
| Renderer | `RendererLayoutMixin`, `RendererGalleryMixin`, `RendererOverlayMixin`, combined in `Renderer` | Layout, animated background, glass panels, result cards, scrolling and the final frame |
| Application | `AppSetupMixin`, `AppLayoutMixin`, `AppActionsMixin`, combined in `ImageProcessingApp` | Window, buttons, layout, status text, render loop, image loading, running the pipeline and closing |
| Entry point | `if __name__ == "__main__":` | Creates the Tk window and starts the app |

### How the interface and the processing work together

1. **LOAD IMAGE** (`choose_image`) reads the selected file and stores it as a BGR array.
2. **RUN PROCESSING** (`process_image`) starts a worker thread that calls `run_pipeline`.
3. When the thread finishes it puts a message in a `queue.Queue`.
4. The Tk main loop calls `poll_queue` regularly, receives the results and sends them to the gallery (`set_results`).
5. `tick` redraws the frame every 40 ms (animated background, cards, scrolling).

Using a thread and a queue keeps the interface responsive while OpenCV is working.

---

## Installation

### 1. Requirements

- Python 3.8 or newer
- `pip`

### 2. Get the project

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 3. (Recommended) Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 4. Install the dependencies

```bash
pip install -r requirements.txt
```

---

## How to Run

```bash
python project_digital_final.py
```

(On Linux/macOS you may need `python3` instead of `python`.)

---

## How to Use the Application

1. Click **LOAD IMAGE** and choose an image file.
2. Click **RUN PROCESSING**. The status bar shows the progress.
3. When it finishes, the 8 result cards appear in the gallery.
4. Scroll through the results with the mouse wheel or the keyboard:

| Key | Action |
|-----|--------|
| `Up` / `Down` | Scroll slowly |
| `Page Up` / `Page Down` | Scroll one page |
| `Home` / `End` | Jump to the first / last card |

5. Click **OUTPUTS** (enabled after the first successful run) to open the folder that contains the saved images.

For best results use an image with clearly distinct objects on a fairly uniform background.

---

## Output Files

The results are saved as PNG files in the `outputs/` folder, next to the script:

| File | Stage |
|------|-------|
| `original_image.png` | 01 Original image |
| `salt_pepper_noise.png` | 02 Image with salt & pepper noise |
| `median_filter.png` | 03 After the median filter |
| `erosion.png` | 04 Erosion |
| `dilation.png` | 05 Dilation |
| `opening.png` | 06 Opening |
| `closing.png` | 07 Closing |
| `watershed_segmentation.png` | 08 Watershed segmentation |

Running the program again overwrites these files.

---

## Tunable Parameters

| Parameter | Where | Default |
|-----------|-------|---------|
| Noise amount | `add_salt_pepper(image, amount=0.025)` | 2.5% of the pixels |
| Median window | `apply_median(noisy, ksize=5)` | 5x5 (must be odd) |
| Morphology kernel | `run_pipeline`, `np.ones((3, 3), np.uint8)` | 3x3 |
| Opening / closing iterations | `apply_opening`, `apply_closing` | 2 each |
| Watershed foreground threshold | `apply_watershed`, `0.38 * dist.max()` | 0.38 |

---

## Notes and Limitations

- The noise is random, so every run gives a slightly different noisy image.
- The mask is built automatically with Otsu thresholding, so the result depends on how well the objects are separated from the background.
- This is an educational project for studying denoising and morphological segmentation.

<!-- Team members: add the names of the team members and the course here. -->
