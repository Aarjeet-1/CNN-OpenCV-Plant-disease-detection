async function readApiError(response) {
  try {
    const payload = await response.json();
    return payload.detail || "The request could not be completed.";
  } catch {
    return "The request could not be completed.";
  }
}

function setAuthTab(tab) {
  const loginForm = document.querySelector("#login-form");
  const signupForm = document.querySelector("#signup-form");
  const heading = document.querySelector("#auth-heading");
  document.querySelectorAll("[data-auth-tab]").forEach((button) => {
    button.classList.toggle("active", button.dataset.authTab === tab);
  });
  loginForm.hidden = tab !== "login";
  signupForm.hidden = tab !== "signup";
  heading.textContent = tab === "login" ? "Welcome back" : "Create your account";
  document.querySelector("#auth-status").textContent = "";
}

async function submitAuth(url, form) {
  const status = document.querySelector("#auth-status");
  const submitButton = form.querySelector("button[type='submit']");
  submitButton.disabled = true;
  status.textContent = "Please wait...";

  try {
    const body = Object.fromEntries(new FormData(form).entries());
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      status.textContent = await readApiError(response);
      return;
    }
    status.textContent = "Success. Redirecting...";
    form.reset();
    location.href = "/";
  } catch {
    status.textContent = "Could not reach the API.";
  } finally {
    submitButton.disabled = false;
  }
}

async function checkAlreadySignedIn() {
  try {
    const response = await fetch("/api/auth/me");
    if (response.ok) {
      location.href = "/";
    }
  } catch {
    // Keep user on auth page if API is temporarily unavailable.
  }
}

document.querySelectorAll("[data-auth-tab]").forEach((button) => {
  button.addEventListener("click", () => setAuthTab(button.dataset.authTab));
});

document.querySelector("#login-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitAuth("/api/auth/login", event.currentTarget);
});

document.querySelector("#signup-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitAuth("/api/auth/signup", event.currentTarget);
});

checkAlreadySignedIn();
