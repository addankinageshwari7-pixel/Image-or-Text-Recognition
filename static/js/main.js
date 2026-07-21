// Drag & drop + preview + copy/download helpers
document.addEventListener("DOMContentLoaded", () => {
  const dz = document.getElementById("dropzone");
  const input = document.getElementById("fileInput");
  const preview = document.getElementById("previewImg");
  const previewWrap = document.getElementById("previewWrap");
  const fileName = document.getElementById("fileName");
  const submitBtn = document.getElementById("submitBtn");

  if (dz && input) {
    dz.addEventListener("click", () => input.click());
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      if (e.dataTransfer.files.length) {
        input.files = e.dataTransfer.files;
        showPreview(input.files[0]);
      }
    });
    input.addEventListener("change", () => {
      if (input.files.length) showPreview(input.files[0]);
    });
  }

  function showPreview(file) {
    const allowed = ["image/jpeg", "image/jpg", "image/png"];
    if (!allowed.includes(file.type)) {
      alert("Only JPG, JPEG, or PNG files are allowed.");
      input.value = "";
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      alert("File is larger than 10 MB.");
      input.value = "";
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      previewWrap.classList.remove("d-none");
      if (fileName) fileName.textContent = file.name;
      if (submitBtn) submitBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  // Copy OCR text
  const copyBtn = document.getElementById("copyText");
  if (copyBtn) {
    copyBtn.addEventListener("click", () => {
      const text = document.getElementById("ocrText").innerText;
      navigator.clipboard.writeText(text).then(() => {
        copyBtn.innerHTML = '<i class="bi bi-check2"></i> Copied';
        setTimeout(() => (copyBtn.innerHTML = '<i class="bi bi-clipboard"></i> Copy'), 1500);
      });
    });
  }
});
