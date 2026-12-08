/** Top bar button that switches between the light and dark themes. */
import { Moon, Sun } from "lucide-react";
import { useState } from "react";

import { IconButton } from "../../components/ui";
import { chooseTheme, currentTheme } from "../../lib/theme";

export function ThemeToggle() {
  const [theme, setTheme] = useState(currentTheme);
  const next = theme === "dark" ? "light" : "dark";
  return (
    <IconButton
      label={`Use ${next} theme`}
      onClick={() => {
        chooseTheme(next);
        setTheme(next);
      }}
    >
      {theme === "dark" ? <Sun size={18} aria-hidden /> : <Moon size={18} aria-hidden />}
    </IconButton>
  );
}
