"""售后政策的确定性计算，对应 data/manuals/src/nimbo-service-policy.md。

保修和退换货资格只按签收日期计算，交给代码而不是模型：结果可测试，模型不会算错天数。
人为损坏、进水等例外需要结合用户描述判断，只作为 notes 返回给 agent。
"""

from datetime import date, timedelta

RETURN_DAYS = 7  # 七天无理由退货
EXCHANGE_DAYS = 15  # 十五天质量问题换货
WARRANTY_DAYS = 365  # 主机、Pro 充电盒 1 年
ACCESSORY_WARRANTY_DAYS = 183  # 充电线、耳塞等配件 6 个月

EXCLUSION_NOTES = [
    "人为损坏（摔坏、挤压变形、后挂折断）不保修",
    "Nimbo Air X1、Nimbo Pro 浸水或游泳导致的损坏不保修；Nimbo Swim X2 在热水、桑拿、潜水中进水不保修",
    "私自拆机或在非授权网点维修不保修",
]


def warranty_status(delivered_at: date | None, today: date) -> dict:
    if delivered_at is None:  # 还没签收：保修和退换期都没开始
        return {
            "delivered": False,
            "in_warranty": False,
            "return_eligible": False,
            "exchange_eligible": False,
            "summary": "订单尚未签收，签收后才开始计算退换货和保修期限",
        }
    days = (today - delivered_at).days
    in_warranty = days <= WARRANTY_DAYS
    status = {
        "delivered": True,
        "days_since_delivery": days,
        "return_eligible": days <= RETURN_DAYS,
        "exchange_eligible": days <= EXCHANGE_DAYS,
        "in_warranty": in_warranty,
        "warranty_until": (delivered_at + timedelta(days=WARRANTY_DAYS)).isoformat(),
        "accessory_warranty_until": (delivered_at + timedelta(days=ACCESSORY_WARRANTY_DAYS)).isoformat(),
        "exclusions": EXCLUSION_NOTES,
    }
    if days <= RETURN_DAYS:
        status["summary"] = f"签收第 {days} 天：可七天无理由退货，质量问题可换货，在保修期内"
    elif days <= EXCHANGE_DAYS:
        status["summary"] = f"签收第 {days} 天：已过七天无理由退货，质量问题可换货，在保修期内"
    elif in_warranty:
        status["summary"] = f"签收第 {days} 天：已过退换货期限，在保修期内，质量问题免费维修"
    else:
        status["summary"] = f"签收第 {days} 天：已过 1 年保修期，只能付费维修"
    return status
