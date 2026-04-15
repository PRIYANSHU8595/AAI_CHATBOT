const backendURL = "http://127.0.0.1:5000"; // Change if backend runs elsewhere

// Check backend connection when page loads
window.addEventListener("DOMContentLoaded", async () => {
    try {
        let res = await fetch(`${backendURL}/load_pdfs`, { method: "OPTIONS" }); // light ping
        document.getElementById("answer").innerHTML = `<p style="color:green;">✅ Backend connected.</p>`;
    } catch (err) {
        document.getElementById("answer").innerHTML = `<p style="color:red;">❌ Backend not running at ${backendURL}</p>`;
    }
});

// Load PDFs button
document.getElementById("loadBtn").addEventListener("click", async () => {
    try {
        let res = await fetch(`${backendURL}/load_pdfs`);
        let data = await res.json();
        alert(data.message);
    } catch (err) {
        alert("Error: Could not connect to backend.");
    }
});

// Ask question button
document.getElementById("askBtn").addEventListener("click", async () => {
    let question = document.getElementById("question").value.trim();
    if (!question) {
        alert("Please enter a question.");
        return;
    }
    try {
        let res = await fetch(`${backendURL}/ask`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question })
        });
        let data = await res.json();
        
        // Always show the output
        document.getElementById("answer").innerHTML = `
            <p><strong>Answer:</strong> ${data.answer || "No answer found."}</p>
            <p><strong>Source PDF:</strong> ${data.file || "Unknown"}</p>

        `;
    } catch (err) {
        document.getElementById("answer").innerHTML = `<p style="color:red;">❌ Could not connect to backend.</p>`;
    }
});
