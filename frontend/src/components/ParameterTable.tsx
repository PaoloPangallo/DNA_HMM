import { Box, Stack, Table, Text, Title } from "@mantine/core";
import type { HMMParameters } from "../api/types";

interface ParameterTableProps {
  title: string;
  parameters: HMMParameters;
  accent?: boolean;
}

const stateLabels = ["Stato 0", "Stato 1"] as const;
const bases = ["A", "C", "G", "T"] as const;
const cellStyle = { fontFamily: "var(--mantine-font-family-monospace)", fontVariantNumeric: "tabular-nums" };
const formatProbability = (value: number) => value.toFixed(4);

export function ParameterTable({ title, parameters, accent = false }: ParameterTableProps) {
  const edge = accent ? "#1c9a77" : "#cbd6e6";
  return (
    <Box component="article" style={{ borderTop: `3px solid ${edge}` }} pt="md" miw={0}>
      <Title order={3} size="1.05rem" c="#0b1739">{title}</Title>
      <Stack gap="lg" mt="md">
        <Box style={{ overflowX: "auto" }}>
          <Text size="xs" fw={700} tt="uppercase" c="#52617a" mb={6}>Distribuzione iniziale pi</Text>
          <Table withTableBorder withColumnBorders horizontalSpacing="sm" verticalSpacing={7} aria-label={`${title}: distribuzione iniziale pi`}>
            <Table.Thead><Table.Tr><Table.Th>Parametro</Table.Th>{stateLabels.map((label) => <Table.Th key={label}>{label}</Table.Th>)}</Table.Tr></Table.Thead>
            <Table.Tbody><Table.Tr><Table.Th scope="row">pi</Table.Th>{parameters.pi.map((value, index) => <Table.Td key={index} style={cellStyle}>{formatProbability(value)}</Table.Td>)}</Table.Tr></Table.Tbody>
          </Table>
        </Box>
        <Box style={{ overflowX: "auto" }}>
          <Text size="xs" fw={700} tt="uppercase" c="#52617a" mb={6}>Matrice di transizione</Text>
          <Table withTableBorder withColumnBorders horizontalSpacing="sm" verticalSpacing={7} aria-label={`${title}: matrice di transizione`}>
            <Table.Thead><Table.Tr><Table.Th>Da / a</Table.Th>{stateLabels.map((label) => <Table.Th key={label}>{label}</Table.Th>)}</Table.Tr></Table.Thead>
            <Table.Tbody>{parameters.transition.map((row, rowIndex) => <Table.Tr key={rowIndex}><Table.Th scope="row">{stateLabels[rowIndex]}</Table.Th>{row.map((value, columnIndex) => <Table.Td key={columnIndex} style={cellStyle}>{formatProbability(value)}</Table.Td>)}</Table.Tr>)}</Table.Tbody>
          </Table>
        </Box>
        <Box style={{ overflowX: "auto" }}>
          <Text size="xs" fw={700} tt="uppercase" c="#52617a" mb={6}>Matrice di emissione</Text>
          <Table withTableBorder withColumnBorders horizontalSpacing="sm" verticalSpacing={7} aria-label={`${title}: matrice di emissione`}>
            <Table.Thead><Table.Tr><Table.Th>Stato / base</Table.Th>{bases.map((base) => <Table.Th key={base}>{base}</Table.Th>)}</Table.Tr></Table.Thead>
            <Table.Tbody>{parameters.emission.map((row, rowIndex) => <Table.Tr key={rowIndex}><Table.Th scope="row">{stateLabels[rowIndex]}</Table.Th>{row.map((value, columnIndex) => <Table.Td key={columnIndex} style={cellStyle}>{formatProbability(value)}</Table.Td>)}</Table.Tr>)}</Table.Tbody>
          </Table>
        </Box>
      </Stack>
    </Box>
  );
}
