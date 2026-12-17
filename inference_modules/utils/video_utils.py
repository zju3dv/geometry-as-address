import imageio

def export_images_to_video(image_list, video_path, fps=30):
    """
    Exports a list of images to a video file.

    Args:
        image_list (list of np.array): List of images to be exported. Each image should be a NumPy array.
        video_path (str): Path to the output video file (e.g., "output.mp4").
        fps (int): Frames per second for the output video.
    """
    # Create a video writer object
    imageio.mimwrite(
        video_path,
        image_list,
        fps=fps,
        quality=8,
        macro_block_size=1,
    )


def load_video_to_images(video_path):
    """
    Loads a video file and returns a list of images.

    Args:
        video_path (str): Path to the input video file (e.g., "input.mp4").

    Returns:
        list of np.array: List of images extracted from the video. Each image is a NumPy array.
    """
    # Read the video file and extract frames as images
    image_list = imageio.mimread(video_path)
    return image_list


def save_png_to_videos(image_paths, video_path, fps=10):
    with imageio.get_writer(video_path, fps=fps, macro_block_size=1) as writer:
        for image_path in image_paths:
            writer.append_data(imageio.imread(image_path))