import type { Config } from 'tailwindcss'

const config: Config = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ['var(--font-inter)', 'system-ui', 'sans-serif'],
      },
      colors: {
        // Medical Color Palette
        'cambridge-blue': '#8AB0AB',
        'indigo-dye': '#094074', 
        'lapis-lazuli': '#3C6997',
        'pink': '#FFC1CF',
        'murrey': '#82204A',
        
        // Semantic color mappings for medical UI
        'medical': {
          'primary': '#094074',      // indigo-dye - main brand color
          'secondary': '#3C6997',    // lapis-lazuli - secondary actions
          'accent': '#8AB0AB',       // cambridge-blue - highlights/active states
          'soft': '#FFC1CF',         // pink - backgrounds/gentle elements
          'dark': '#82204A',         // murrey - text/emphasis
        },
        
        // Status colors using the palette
        'status': {
          'connected': '#8AB0AB',    // cambridge-blue for connected
          'disconnected': '#82204A', // murrey for errors/disconnected
          'warning': '#FFC1CF',      // pink for warnings
          'info': '#3C6997',         // lapis-lazuli for info
        },
        
        // Vital signs colors
        'vitals': {
          'heart': '#82204A',        // murrey for heart rate
          'oxygen': '#3C6997',       // lapis-lazuli for SpO2
          'respiratory': '#8AB0AB',  // cambridge-blue for respiratory
          'pressure': '#094074',     // indigo-dye for blood pressure
          'temperature': '#FFC1CF',  // pink for temperature
        }
      },
      spacing: {
        '18': '4.5rem',
        '22': '5.5rem',
      },
      borderRadius: {
        'medical': '12px',
        'card': '16px',
      },
      boxShadow: {
        'medical': '0 4px 6px -1px rgba(9, 64, 116, 0.1), 0 2px 4px -1px rgba(9, 64, 116, 0.06)',
        'card': '0 10px 15px -3px rgba(9, 64, 116, 0.1), 0 4px 6px -2px rgba(9, 64, 116, 0.05)',
        'soft': '0 1px 3px 0 rgba(138, 176, 171, 0.1), 0 1px 2px 0 rgba(138, 176, 171, 0.06)',
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'fade-in': 'fadeIn 0.5s ease-in-out',
      },
      keyframes: {
        fadeIn: {
          '0%': { opacity: '0', transform: 'translateY(10px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        }
      }
    },
  },
  plugins: [],
}

export default config
