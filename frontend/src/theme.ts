import {
  createTheme,
  type MantineColorsTuple,
  type MantineThemeOverride,
} from "@mantine/core";

const datasetBlue: MantineColorsTuple = [
  "#edf3ff",
  "#dce7ff",
  "#b8ceff",
  "#8aafff",
  "#5e90fb",
  "#2f6fed",
  "#245bcf",
  "#1d49aa",
  "#183d8c",
  "#143574",
];

const trainingGreen: MantineColorsTuple = [
  "#e9faf5",
  "#d5f2e8",
  "#ace3d2",
  "#80d2ba",
  "#59c1a4",
  "#1c9a77",
  "#168566",
  "#116b53",
  "#0d5945",
  "#094a39",
];

export const trainingGreenText = trainingGreen[7];

const analysisAmber: MantineColorsTuple = [
  "#fff7e8",
  "#fcebd0",
  "#f6d6a0",
  "#edbe6d",
  "#e5a943",
  "#d9922e",
  "#ba7520",
  "#985b18",
  "#7c4815",
  "#663b12",
];

export const theme: MantineThemeOverride = createTheme({
  primaryColor: "datasetBlue",
  primaryShade: 5,
  colors: {
    datasetBlue,
    trainingGreen,
    analysisAmber,
  },
  fontFamily: "Aptos, Segoe UI, sans-serif",
  fontFamilyMonospace: "IBM Plex Mono, Consolas, monospace",
  headings: {
    fontFamily: "Aptos Display, Segoe UI, sans-serif",
    fontWeight: "650",
  },
  defaultRadius: "sm",
  focusRing: "auto",
  cursorType: "pointer",
});
