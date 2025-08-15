import streamlit as st
import tempfile
import os
from util import write_csv
from processing import process_video
from interpolation import interpolate_results
from visualization import visualize_results

def main():
    st.title("Automatic License Plate Recognition")
    st.write("Upload a video to detect license plates.")

    if 'download_button_visible' not in st.session_state:
        st.session_state.download_button_visible = False
    if 'video_processed' not in st.session_state:
        st.session_state.video_processed = False
    if 'output_video_path' not in st.session_state:
        st.session_state.output_video_path = None

    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])

    if uploaded_file is not None:
        st.session_state.download_button_visible = False
        st.session_state.video_processed = False
        st.video(uploaded_file)
        if st.button("Process Video"):
            with st.spinner("Processing video..."):
                tfile = tempfile.NamedTemporaryFile(delete=False)
                tfile.write(uploaded_file.read())
                video_path = tfile.name

                progress_bar = st.progress(0)
                status_text = st.empty()

                status_text.info("⏳ Starting video processing...")
                results, max_frames = process_video(video_path, progress_bar)
                
                if not results:
                    st.warning("No license plates detected.")
                    return

                status_text.info("✅ Video processing complete! Saving detection results...")
                csv_path = os.path.join(tempfile.gettempdir(), "results.csv")
                write_csv(results, csv_path)
                
                status_text.info("✅ Results saved! Interpolating for smoother tracking...")
                interpolated_csv_path = os.path.join(tempfile.gettempdir(), "results_interpolated.csv")
                interpolate_results(csv_path, interpolated_csv_path)

                status_text.info("✅ Interpolation complete! Generating output video...")
                output_video_path = os.path.join(tempfile.gettempdir(), "output.mp4")
                visualize_results(video_path, interpolated_csv_path, output_video_path, max_frames)
                
                status_text.success("✅ Output video generated!")
                
                st.session_state.output_video_path = output_video_path
                st.session_state.video_processed = True
                st.session_state.download_button_visible = True

                progress_bar.progress(1.0, text="Processing complete!")

    if st.session_state.download_button_visible:
        with open(st.session_state.output_video_path, 'rb') as f:
            video_bytes = f.read()
        st.download_button(
            label="Download Video",
            data=video_bytes,
            file_name="output.mp4",
            mime="video/mp4"
        )

if __name__ == "__main__":
    main()
