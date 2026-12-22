interface Props {
  displayText: string;
  formatType: "INDIAN_HSRP" | "INDIAN_BH" | "GENERIC";
  small?: boolean;
}

export function PlateBadge({ displayText, formatType, small }: Props) {
  const cls =
    formatType === "INDIAN_BH"
      ? "plate-badge bh"
      : formatType === "GENERIC"
        ? "plate-badge generic"
        : "plate-badge";

  return (
    <span className={`${cls}${small ? " sm" : ""}`}>
      {formatType === "INDIAN_HSRP" && <span className="ind-strip">IND</span>}
      {formatType === "INDIAN_BH" && (
        <span className="ind-strip" style={{ background: "#b45309" }}>
          BH
        </span>
      )}
      <span className="plate-text">{displayText || "UNREADABLE"}</span>
    </span>
  );
}
