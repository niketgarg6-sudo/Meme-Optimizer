import shutil
import os

def create_archive():
    source_dir = os.path.join("archive", "memes")
    output_filename = "archive"
    
    if not os.path.exists(source_dir):
        print(f"Error: '{source_dir}' does not exist.")
        return

    print(f"Zipping '{source_dir}' to '{output_filename}.zip'...")
    shutil.make_archive(output_filename, 'zip', "archive")
    print("Done! You can now upload 'archive.zip' to Google Colab.")

if __name__ == "__main__":
    create_archive()
