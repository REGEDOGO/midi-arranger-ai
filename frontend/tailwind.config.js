/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        fl: {
          chassis: "#14171c",
          panel: "#1d2128",
          surface: "#262b34",
          raised: "#2f3640",
          border: "#383f4b",
          borderLight: "#495262",
          orange: "#ff7a00",
          mint: "#00e5a8",
          amber: "#ffb800",
          crimson: "#ff3b5c",
          stepGrey: "#3b424f",
          stepBurgundy: "#4c3339",
          text: "#e2e8f0",
          muted: "#8a94a6",
        },
      },
      fontFamily: {
        mono: ["JetBrains Mono", "Consolas", "Monaco", "monospace"],
      },
    },
  },
  plugins: [],
};
