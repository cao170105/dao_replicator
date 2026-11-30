// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * LiquidDAO - cơ chế quản trị ủy quyền lỏng (liquid democracy) có "thưởng tham gia".
 *
 * Mô hình replicator cho thấy: nếu thưởng r < c_v - c_d thì chiến lược Delegator thống trị
 * Active voter (nghịch lý thờ ơ). Hợp đồng này hiện thực hóa biện pháp chính sách rút ra từ mô hình:
 *   - Active voter nhận thưởng tham gia `participationReward` (từ treasury) khi bỏ phiếu trực tiếp.
 *   - Delegator có thể ủy quyền / hủy ủy quyền bất kỳ lúc nào (tối đa 1 bước, tránh chuỗi dài).
 *   - Trần quyền lực `maxPowerBps` cho 1 địa chỉ -> hạn chế cá mập thông đồng.
 *
 * LƯU Ý: phần mô phỏng tiến hóa (replicator, ABM 1000 vòng) chạy OFF-CHAIN vì tốn tính toán;
 * chỉ cơ chế quản trị + tham số r* tìm được từ mô hình mới được triển khai on-chain (kiến trúc hybrid).
 */
contract LiquidDAO {
    // ---------------- Token đơn giản (snapshot cố định để demo) ----------------
    mapping(address => uint256) public balanceOf;
    uint256 public totalSupply;

    // ---------------- Ủy quyền ----------------
    mapping(address => address) public delegateOf;      // 0x0 = tự bỏ phiếu
    mapping(address => uint256) public delegatedPower;  // tổng token được ủy quyền cho 1 địa chỉ

    // ---------------- Đề xuất ----------------
    struct Proposal {
        address proposer;
        uint256 forVotes;
        uint256 againstVotes;
        uint256 deadline;
        uint256 amount;           // số tiền xin giải ngân từ treasury
        address payable payee;
        bool executed;
    }
    Proposal[] public proposals;
    mapping(uint256 => mapping(address => bool)) public voted;

    // ---------------- Tham số chính sách (rút ra từ mô hình) ----------------
    address public owner;
    uint256 public participationReward;  // r : thưởng cho mỗi lượt bỏ phiếu trực tiếp (wei)
    uint256 public maxPowerBps = 1000;   // trần 10% tổng cung cho 1 địa chỉ (basis points)
    uint256 public quorumBps = 2000;     // quorum 20%

    event Delegated(address indexed from, address indexed to, uint256 amount);
    event Voted(uint256 indexed id, address indexed voter, bool support, uint256 power);
    event ProposalCreated(uint256 indexed id, address proposer, uint256 amount);
    event Executed(uint256 indexed id, bool passed);

    modifier onlyOwner() { require(msg.sender == owner, "not owner"); _; }

    constructor(uint256 rewardWei) payable {
        owner = msg.sender;
        participationReward = rewardWei;
    }

    receive() external payable {}

    // Cấp token ban đầu (demo)
    function mint(address to, uint256 amt) external onlyOwner {
        balanceOf[to] += amt; totalSupply += amt;
    }

    function setReward(uint256 r) external onlyOwner { participationReward = r; }

    // ---------------- Ủy quyền ----------------
    function delegate(address to) external {
        require(to != msg.sender, "self");
        require(delegateOf[to] == address(0), "no chain delegation");   // không cho ủy quyền bắc cầu
        require(delegatedPower[msg.sender] == 0, "you are a delegate");
        address old = delegateOf[msg.sender];
        uint256 bal = balanceOf[msg.sender];
        if (old != address(0)) delegatedPower[old] -= bal;
        delegateOf[msg.sender] = to;
        delegatedPower[to] += bal;
        emit Delegated(msg.sender, to, bal);
    }

    function undelegate() external {
        address old = delegateOf[msg.sender];
        require(old != address(0), "not delegating");
        delegatedPower[old] -= balanceOf[msg.sender];
        delegateOf[msg.sender] = address(0);
    }

    function votingPower(address a) public view returns (uint256) {
        uint256 own = delegateOf[a] == address(0) ? balanceOf[a] : 0;
        uint256 p = own + delegatedPower[a];
        uint256 cap = (totalSupply * maxPowerBps) / 10000;
        return p > cap ? cap : p;
    }

    // ---------------- Đề xuất & bỏ phiếu ----------------
    function propose(uint256 amount, address payable payee, uint256 duration) external returns (uint256 id) {
        require(balanceOf[msg.sender] > 0, "no tokens");
        proposals.push(Proposal(msg.sender, 0, 0, block.timestamp + duration, amount, payee, false));
        id = proposals.length - 1;
        emit ProposalCreated(id, msg.sender, amount);
    }

    function vote(uint256 id, bool support) external {
        Proposal storage pr = proposals[id];
        require(block.timestamp < pr.deadline, "closed");
        require(!voted[id][msg.sender], "already voted");
        uint256 power = votingPower(msg.sender);
        require(power > 0, "no power");
        voted[id][msg.sender] = true;
        if (support) pr.forVotes += power; else pr.againstVotes += power;
        // thưởng tham gia cho người bỏ phiếu TRỰC TIẾP (r trong mô hình)
        if (delegateOf[msg.sender] == address(0) && address(this).balance >= participationReward) {
            (bool ok, ) = payable(msg.sender).call{value: participationReward}("");
            require(ok, "reward failed");
        }
        emit Voted(id, msg.sender, support, power);
    }

    function execute(uint256 id) external {
        Proposal storage pr = proposals[id];
        require(block.timestamp >= pr.deadline && !pr.executed, "not ready");
        pr.executed = true;
        uint256 total = pr.forVotes + pr.againstVotes;
        bool quorumOk = total * 10000 >= totalSupply * quorumBps;
        bool passed = quorumOk && pr.forVotes > pr.againstVotes;
        if (passed && address(this).balance >= pr.amount) {
            (bool ok, ) = pr.payee.call{value: pr.amount}("");
            require(ok, "pay failed");
        }
        emit Executed(id, passed);
    }

    function proposalCount() external view returns (uint256) { return proposals.length; }
}
