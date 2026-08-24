fetch("http://localhost:5000/translate", {

    method: "POST",

    headers: {
        "Content-Type": "application/json"
    },

    body: JSON.stringify({
        text: "सड़क पर बड़ा गड्ढा है",
        language: "hi-IN"
    })

})
    .then(res => res.json())
    .then(console.log)