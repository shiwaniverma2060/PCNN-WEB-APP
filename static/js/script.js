// static/js/script.js

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("upload-form");
  const fileInput = form.querySelector('input[type="file"]');
  const originalImg = document.getElementById("original-img");
  const enhancedImg = document.getElementById("enhanced-img");

  form.addEventListener("submit", async (e) => {
    e.preventDefault();

    // 1) Display the original preview
    const file = fileInput.files[0];
    if (!file) return;
    originalImg.src = URL.createObjectURL(file);

    // 2) Show a loading indicator on the enhanced side
    enhancedImg.src = "";
    enhancedImg.alt = "Enhancing… please wait";

    // 3) Prepare form data and send
    const formData = new FormData(form);
    try {
      const resp = await fetch("/", {
        method: "POST",
        body: formData,
      });
      if (!resp.ok) throw new Error(`Server error: ${resp.status}`);

      // 4) Read the resulting blob and display it
      const blob = await resp.blob();
      const enhancedUrl = URL.createObjectURL(blob);
      enhancedImg.src = enhancedUrl;
      enhancedImg.alt = "Enhanced Image";
    } catch (err) {
      enhancedImg.alt = `Error: ${err.message}`;
    }
  });
});
